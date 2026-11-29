"""ffmpeg/ffprobe wrappers: probe, 16 kHz mono audio, thinned keyframes."""
from __future__ import annotations

import json
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

from .types import FrameRef, ProbeInfo

SR = 16000
_PTS = re.compile(r"pts_time:\s*([0-9.]+)")


class MediaError(RuntimeError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise MediaError(p.stderr.strip()[-600:] or f"{cmd[0]} failed")
    return p


def probe(video: Path) -> ProbeInfo:
    try:
        p = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(video)])
    except MediaError as e:
        raise MediaError("This file could not be read as a video.") from e
    d = json.loads(p.stdout or "{}")
    streams = d.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise MediaError("No video stream found: is this a video file?")
    num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den) if den and float(den) else 0.0
    dur = float(d.get("format", {}).get("duration") or v.get("duration") or 0.0)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return ProbeInfo(dur, int(v.get("width", 0)), int(v.get("height", 0)), fps, has_audio)


def extract_audio(video: Path, out_wav: Path) -> Path:
    _run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(out_wav)])
    return out_wav


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def extract_frames(video: Path, out_dir: Path, every_s: float = 6.0, width: int = 960, max_frames: int = 900) -> list[FrameRef]:
    out_dir.mkdir(parents=True, exist_ok=True)
    vf = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{every_s})',scale={width}:-2,showinfo"
    p = _run(["ffmpeg", "-hide_banner", "-y", "-skip_frame", "nokey", "-i", str(video), "-vf", vf,
              "-fps_mode", "vfr", "-q:v", "4", str(out_dir / "f%06d.jpg")])
    times = [float(x) for x in _PTS.findall(p.stderr)]
    files = sorted(out_dir.glob("f*.jpg"))
    refs = [FrameRef(t, str(f)) for t, f in zip(times, files)]
    if len(refs) > max_frames:
        step = len(refs) / max_frames
        refs = [refs[int(i * step)] for i in range(max_frames)]
    return refs
