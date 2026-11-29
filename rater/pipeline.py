"""Orchestrates the stages for one recording. Used by the app and by the sample scripts."""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import media
from .asr import Transcriber
from .report import render_html, to_json
from .rubric import assess
from .semantic import SemanticMatcher, fastembed_fn
from .signals import compute_signals
from .speakers import SpeakerEmbedder, assign_roles, embed_segments, speaker_model_path
from .textsig import PHRASES
from .types import FrameInfo, ProbeInfo, Signal, Transcript
from .vision import FaceDetector, run_vision, yunet_path

Progress = Callable[[float, str], None]


@dataclass
class Config:
    whisper_model: str = "base"            # docs/benchmark.md: small misses the 8-min budget on the Space
    cpu_threads: int = 2
    asr_budget_s: float = 5300             # docs/benchmark.md
    frame_every_s: float = 6.0
    max_frames: int = 900
    speaker_model: str = "wespeaker_en_voxceleb_resnet34_LM.onnx"
    cluster_threshold: float = 0.5         # docs/speaker-validation.md
    min_gap: float = 0.15                  # below this the class is treated as one voice
    semantic_threshold: dict = field(default_factory=lambda: {"rapport": 0.78})   # homework is phrase-only


class Models:
    """Loads each model once (lazily) and keeps it for every job."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._t = self._e = self._f = self._s = None

    @property
    def transcriber(self) -> Transcriber:
        self._t = self._t or Transcriber(self.cfg.whisper_model, self.cfg.cpu_threads)
        return self._t

    @property
    def embedder(self) -> SpeakerEmbedder:
        self._e = self._e or SpeakerEmbedder(speaker_model_path(self.cfg.speaker_model), self.cfg.cpu_threads)
        return self._e

    @property
    def faces(self) -> FaceDetector:
        self._f = self._f or FaceDetector(yunet_path())
        return self._f

    @property
    def semantic(self) -> SemanticMatcher | None:
        if self._s is None:
            try:
                self._s = SemanticMatcher(fastembed_fn(), PHRASES["prototypes"], self.cfg.semantic_threshold)
            except Exception:          # phrase matching still works without it
                self._s = False
        return self._s or None

    def warm_up(self) -> None:
        _ = self.transcriber, self.embedder, self.faces, self.semantic


@dataclass
class Analysis:
    probe: ProbeInfo
    transcript: Transcript
    frames: list[FrameInfo]
    signals: dict[str, Signal]
    flags: list[str]
    timings: dict[str, float] = field(default_factory=dict)


def reliability_flags(probe: ProbeInfo, tr: Transcript, frames: list[FrameInfo], n_embedded: int) -> list[str]:
    f = []
    if not probe.has_audio:
        f.append("The recording has no audio track: only on-screen signals could be measured.")
    elif not tr.segments:
        f.append("No speech was found in the audio.")
    if tr.translated:
        f.append(f"Speech detected as '{tr.language}' and translated to English: wording-based signals are less reliable.")
    if getattr(tr, "mixed_language", False):
        f.append("Some of the speech may not be English, or the language was uncertain: wording-based signals may be "
                 "less reliable.")
    t_s = sum(s.duration for s in tr.segments if s.role == "teacher")
    c_s = sum(s.duration for s in tr.segments if s.role == "child")
    if c_s > 0 and t_s / (t_s + c_s) < 0.5:
        f.append("The main voice is not clearly the teacher's (a one-to-one class?): teacher and child roles may be "
                 "swapped.")
    if tr.mode == "windows":
        f.append(f"Transcribed {tr.covered_s / 60:.0f} of {probe.duration_s / 60:.0f} minutes (opening, closing and "
                 "samples in between) to stay within the time limit.")
    if len(frames) < 20:
        f.append(f"Only {len(frames)} video frames could be checked.")
    if probe.has_audio and tr.segments and n_embedded < 3:
        f.append("Could not tell the teacher's voice from the children's: interaction signals are missing.")
    if 0 < probe.duration_s < 600:
        f.append("The recording is under 10 minutes long.")
    return f


def analyse(video: Path, workdir: Path, models, cfg: Config, progress: Progress) -> Analysis:
    tm: dict[str, float] = {}
    t = time.time()
    progress(0.02, "Reading the video")
    probe = media.probe(video)
    tm["probe"] = time.time() - t
    audio = np.zeros(0, np.float32)
    if probe.has_audio:
        t = time.time()
        progress(0.05, "Extracting audio")
        audio = media.load_wav(media.extract_audio(video, workdir / "audio.wav"))
        tm["audio"] = time.time() - t
    t = time.time()
    progress(0.10, "Sampling video frames")
    refs = media.extract_frames(video, workdir / "frames", cfg.frame_every_s, 960, cfg.max_frames)
    tm["frames"] = time.time() - t
    t = time.time()
    if len(audio) > media.SR:
        tr = models.transcriber.transcribe(audio, cfg.asr_budget_s, lambda x: progress(0.12 + 0.58 * x, "Transcribing speech"))
    else:
        tr = Transcript("en", 0.0, False, "full", [(0.0, probe.duration_s)], [])
    tm["asr"] = time.time() - t
    t = time.time()
    progress(0.72, "Telling the teacher's voice from the children's")
    emb = embed_segments(audio, tr.segments, models.embedder,
                         lambda x: progress(0.72 + 0.07 * x, "Telling the teacher's voice from the children's")
                         ) if tr.segments else {}
    assign_roles(tr.segments, emb, cfg.cluster_threshold, cfg.min_gap)
    tm["speakers"] = time.time() - t
    t = time.time()
    progress(0.80, "Checking the teacher on camera")
    frames = run_vision(refs, models.faces, lambda x: progress(0.80 + 0.12 * x, "Checking the teacher on camera"))
    tm["vision"] = time.time() - t
    t = time.time()
    progress(0.93, "Measuring the class")
    sig = compute_signals(tr, frames, audio, models.semantic)
    tm["signals"] = time.time() - t
    return Analysis(probe, tr, frames, sig, reliability_flags(probe, tr, frames, len(emb)), tm)


def run_job(video: Path, models, cfg: Config, cal: dict, progress: Progress) -> tuple[str, dict]:
    """Analyse one recording and return (report HTML, result dict). All temp files are removed."""
    workdir = Path(tempfile.mkdtemp(prefix="classrater_"))
    try:
        a = analyse(video, workdir, models, cfg, progress)
        res = assess({k: s.value for k, s in a.signals.items()}, cal, a.flags)
        progress(1.0, "Done")
        return (render_html(res, a.signals, cal, a.transcript.segments, a.frames, a.probe.duration_s, a.flags),
                to_json(res, a.signals, a.flags))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def samples_from_data(data_dir: Path) -> dict:
    """Calibration input from scripts/extract_samples.py output (data/*.json, git-ignored)."""
    out = {}
    for p in sorted(Path(data_dir).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("label"):
            out[d["id"]] = {"label": d["label"], "values": {k: s["value"] for k, s in d["signals"].items()}}
    return out
