# Class Rater Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Gradio app on a free Hugging Face Space that rates an 8x8 chess-class recording Poor/Average/Good/Excellent from its audio and video, with timestamped evidence, using only local open-source models.

**Architecture:** A staged pipeline (`ingest → media → asr → speakers → vision → signals → rubric → report`). Each stage is one module in `rater/` passing plain dataclasses from `rater/types.py`. The rubric's thresholds come from running the same pipeline on the 10 labelled sample videos locally (`scripts/extract_samples.py` → `scripts/calibrate.py` → committed `rater/calibration.json`).

**Tech Stack:** Python 3.11 · faster-whisper 1.2 (CTranslate2, int8 CPU) · sherpa-onnx 2.0 (speaker embeddings, ONNX) · scikit-learn (clustering) · librosa (pitch) · OpenCV 4.x headless (YuNet faces) · fastembed (bge-small sentence embeddings, ONNX) · gdown + requests (links) · Gradio 6.32 · pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-class-rater-design.md`

## Global Constraints

- **No external AI services.** Every model runs in-process on CPU. No API keys anywhere.
- **No torch.** Inference uses CTranslate2 and ONNX Runtime only, keeping the Space image light.
- **Confidential data never enters git**: no `.mp4/.wav/.vtt/.srt`, frames, `feedbacks.pdf`, transcripts, or names. `data/`, `frames/` and `submission/` are git-ignored. Tests use synthetic data only.
- **The live Space is tested with the synthetic mock class only**, never a sample recording.
- **Runtime target:** 10 min or less end to end for a 60-min class at `cpu_threads=2`.
- **Python 3.11.** Run everything from the repo root with the venv's Python: `.venv/Scripts/python` (Windows).
- **Commits:** Chris's rule is never commit or push without his explicit approval. Every "Commit" step runs only once he has approved commits for this plan (asked at handoff). Pushes and publishing always need a separate OK.
- **Rate the class, not the teacher:** no code path reads speaker names at inference time. `.vtt` files are read only by validation scripts.
- **User-facing copy** is plain English. Every observation carries a timestamp, a quote or a number, or says "not enough evidence".

## Review Focus

1. **Recording with no audio track or no speech:** the job finishes with a video-only result, low confidence and a clear "no speech found" note, never a crash. *(Test: Task 12 `test_analyse_without_audio`.)*
2. **Long recording (≥90 min) or a slow CPU:** windowed transcription keeps ASR inside the budget, and the report states the coverage. *(Test: Task 4 `test_plan_windows_long_class_stays_in_budget`.)*
3. **Non-English or code-mixed class:** translated to English, flagged, confidence lowered. *(Test: Task 12 `test_flags_non_english`.)*
4. **Bad link** (Drive file not shared, an HTML page, YouTube, a private IP): a clear message, no crash, no server-side request to internal addresses. *(Tests: Task 13 `test_rejects_youtube`, `test_rejects_private_ip`, `test_rejects_html_response`.)*
5. **One-to-one class or no faces or screen share at all:** unmeasurable signals become `None`, criteria renormalise, and the report says "not enough evidence". *(Tests: Task 10 `test_overall_renormalises_missing_criteria`, Task 11 `test_report_says_not_enough_evidence`.)*

---

### Task 1: Environment, model smoke test, Whisper CPU benchmark

**Files:**
- Create: `requirements.txt`, `requirements-dev.txt`, `packages.txt`
- Create: `scripts/make_mock_class.ps1`
- Create: `scripts/smoke_models.py`
- Create: `scripts/bench_asr.py`
- Create: `docs/benchmark.md`

**Interfaces:**
- Produces: a working `.venv`; `mock/mock_class.mp4` (git-ignored via `*.mp4`); the chosen Whisper size and ASR budget written to `docs/benchmark.md`, then used as `Config.whisper_model` and `Config.asr_budget_s` in Task 12.

- [ ] **Step 1: Create the venv and pinned requirements**

`requirements.txt`:
```
faster-whisper==1.2.1
sherpa-onnx==2.0.3
scikit-learn==1.9.1
librosa==0.11.0
opencv-python-headless>=4.10,<5
fastembed==0.9.1
gdown==6.5.2
requests>=2.32
pyyaml==6.0.4
numpy>=1.26,<3
gradio==6.32.0
```
`requirements-dev.txt`:
```
-r requirements.txt
pytest>=8
```
`packages.txt` (HF Space apt packages):
```
ffmpeg
```
Run:
```bash
cd "<repo>" && python -m venv .venv && .venv/Scripts/python -m pip install -U pip && .venv/Scripts/python -m pip install -r requirements-dev.txt
```
Expected: installs cleanly. If a pin has no wheel for Windows/py3.11, use the newest version that does and update the pin.

- [ ] **Step 2: Write the mock-class generator** (`scripts/make_mock_class.ps1`)

```powershell
# Builds a synthetic ~2-minute "chess class" (Windows TTS, two voices, chessboard video).
# Contains no real recording: safe to upload to the live Space for end-to-end tests.
param([string]$Out = "mock/mock_class.mp4", [int]$Repeat = 1)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$tmp = Join-Path $env:TEMP ("mockclass_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
$lines = @(
  @("T", "Hello everyone, good evening! How are you all today?"),
  @("S", "Hello ma'am, I am fine."),
  @("T", "Very good. Riya, how was your day at school?"),
  @("S", "It was good ma'am, I played chess with my brother."),
  @("T", "Excellent! We have a new friend today. Arjun, can you introduce yourself?"),
  @("S", "My name is Arjun and I am in class four."),
  @("T", "Welcome Arjun! Today we will learn how the knight moves on the board."),
  @("T", "The knight moves in an L shape. Two squares forward and one square to the side."),
  @("T", "Arjun, where can the knight on g1 move?"),
  @("S", "It can go to f3 ma'am."),
  @("T", "Well done Arjun! Riya, can the knight jump over the pawn?"),
  @("S", "Yes ma'am, the knight can jump."),
  @("T", "Perfect, great answer. Now let us solve a puzzle. White to move and win the queen."),
  @("S", "Knight to d5, fork!"),
  @("T", "Brilliant, that is a fork on the king and queen."),
  @("T", "So today we learned how the knight moves and what a fork is."),
  @("T", "For homework, please solve the five knight puzzles on lichess before the next class."),
  @("S", "Okay ma'am, thank you."),
  @("T", "Thank you everyone. Bye bye, see you in the next class. Take care!")
)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$names = @($synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name })
# Pick one female and one male voice so the two speakers sound clearly different.
$voices = @($synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo })
$teacher = ($voices | Where-Object { $_.Gender -eq "Female" } | Select-Object -First 1).Name; if (-not $teacher) { $teacher = $names[0] }
$student = ($voices | Where-Object { $_.Gender -eq "Male" } | Select-Object -First 1).Name; if (-not $student) { $student = $names[-1] }
$list = New-Object System.Collections.Generic.List[string]
$i = 0
for ($r = 0; $r -lt $Repeat; $r++) {
  foreach ($l in $lines) {
    $synth.SelectVoice($(if ($l[0] -eq "T") { $teacher } else { $student }))
    $f = Join-Path $tmp ("{0:D4}.wav" -f $i); $i++
    $synth.SetOutputToWaveFile($f); $synth.Speak($l[1])
    $list.Add("file '$($f -replace '\\','/')'")
    $list.Add("file '$((Join-Path $tmp 'gap.wav') -replace '\\','/')'")
  }
}
$synth.SetOutputToNull(); $synth.Dispose()
ffmpeg -v error -y -f lavfi -i "anullsrc=r=22050:cl=mono" -t 0.6 (Join-Path $tmp "gap.wav")
Set-Content -Path (Join-Path $tmp "list.txt") -Value $list -Encoding ascii
ffmpeg -v error -y -f concat -safe 0 -i (Join-Path $tmp "list.txt") -ar 16000 -ac 1 (Join-Path $tmp "speech.wav")
New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null
ffmpeg -v error -y -f lavfi -i "color=s=1280x720:r=5,geq=lum='if(mod(floor(X/90)+floor(Y/90),2),200,90)':cb=128:cr=128" -i (Join-Path $tmp "speech.wav") -shortest -c:v libx264 -tune stillimage -pix_fmt yuv420p -g 25 -c:a aac -b:a 64k $Out
Remove-Item -Recurse -Force $tmp
Write-Output "Wrote $Out"
```
Run: `pwsh -File scripts/make_mock_class.ps1`
Expected: `Wrote mock/mock_class.mp4`, about 2 minutes long (check with `ffprobe`).

- [ ] **Step 3: Write the model smoke test** (`scripts/smoke_models.py`)

```python
"""Download every model once and prove each runs on the mock class. Prints timings only."""
import subprocess, sys, tempfile, time, wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / "mock" / "mock_class.mp4"


def load_audio(mp4: Path) -> np.ndarray:
    wav = Path(tempfile.mkdtemp()) / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
    with wave.open(str(wav)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def main() -> None:
    audio = load_audio(MOCK)
    t = time.time()
    from faster_whisper import WhisperModel
    m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)
    segs, info = m.transcribe(audio, vad_filter=True, word_timestamps=True, beam_size=1)
    segs = list(segs)
    print(f"whisper: lang={info.language} p={info.language_probability:.2f} segs={len(segs)} words={sum(len(s.words or []) for s in segs)} {time.time()-t:.1f}s")

    t = time.time()
    import sherpa_onnx
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("csukuangfj/speaker-embedding-models", "wespeaker_en_voxceleb_resnet34_LM.onnx")
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=p, num_threads=2, debug=False, provider="cpu")
    assert cfg.validate(), "speaker config invalid"
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    st = ex.create_stream(); st.accept_waveform(sample_rate=16000, waveform=audio[: 16000 * 3]); st.input_finished()
    emb = np.array(ex.compute(st))
    print(f"speaker: dim={emb.shape[0]} {time.time()-t:.1f}s")

    t = time.time()
    import cv2
    yp = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
    det = cv2.FaceDetectorYN.create(yp, "", (320, 320), 0.6, 0.3, 5000)
    img = np.zeros((540, 960, 3), np.uint8); det.setInputSize((960, 540)); _, faces = det.detect(img)
    print(f"yunet: cv2={cv2.__version__} faces_on_black={0 if faces is None else len(faces)} {time.time()-t:.1f}s")

    t = time.time()
    from fastembed import TextEmbedding
    te = TextEmbedding("BAAI/bge-small-en-v1.5")
    v = np.array(list(te.embed(["how was your day", "for homework solve these puzzles"])))
    print(f"fastembed: shape={v.shape} {time.time()-t:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
```
Run: `.venv/Scripts/python scripts/smoke_models.py`
Expected: four lines, with whisper `lang=en`, speaker `dim=256`, yunet `faces_on_black=0`, fastembed `shape=(2, 384)`. If `cv2.FaceDetectorYN` is missing, the OpenCV pin is wrong: fix the pin.

- [ ] **Step 4: Write the ASR benchmark** (`scripts/bench_asr.py`)

```python
"""Time faster-whisper sizes at 2 CPU threads on 10 minutes of a local sample. Prints numbers only."""
import argparse, subprocess, tempfile, time, wave
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--start", type=float, default=300)
ap.add_argument("--seconds", type=float, default=600)
ap.add_argument("--sizes", default="base,small")
a = ap.parse_args()

wav = Path(tempfile.mkdtemp()) / "a.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a.start), "-t", str(a.seconds), "-i", a.video,
                "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
with wave.open(str(wav)) as w:
    audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
for size in a.sizes.split(","):
    m = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=2)
    t = time.time()
    segs, _ = m.transcribe(audio, vad_filter=True, word_timestamps=True, beam_size=1, condition_on_previous_text=False)
    n = sum(len(s.words or []) for s in segs)
    el = time.time() - t
    print(f"{size}: {el:.0f}s for {a.seconds/60:.0f} min audio -> x{a.seconds/el:.1f} realtime, {n} words; 60-min class ~ {60*el/a.seconds:.1f} min")
```
Run: `.venv/Scripts/python scripts/bench_asr.py "<dataset>/excellent/<first .mp4 in the folder>"`
Expected: one line per size.

- [ ] **Step 5: Record the decision in `docs/benchmark.md`**

The rule, from the spec: pick the largest size whose "60-min class" estimate is ≤ 8 min, then set `asr_budget_s = 8 * 60 * realtime_factor` (the seconds of audio transcribable in 8 min). Laptop CPUs are faster per core than the Space's, so divide the measured realtime factor by **1.5** as a safety margin. Write a table of the measurements and one line: `Chosen: <size>, asr_budget_s=<n>`.

- [ ] **Step 6: Commit**

```bash
git add requirements.txt requirements-dev.txt packages.txt scripts/make_mock_class.ps1 scripts/smoke_models.py scripts/bench_asr.py docs/benchmark.md .gitignore docs/superpowers
git commit -m "chore: environment, model smoke test, ASR benchmark"
```

---

### Task 2: Core types and the Zoom VTT parser

**Files:**
- Create: `rater/__init__.py` (empty), `rater/types.py`, `rater/vtt.py`
- Test: `tests/test_types.py`, `tests/test_vtt.py`

**Interfaces:**
- Produces (used by every later task):
  - `Role = Literal["teacher","child","media","unknown"]`, `FrameKind = Literal["share","speaker","camera_off","other"]`, `Rating`, `RATINGS = ("Poor","Average","Good","Excellent")`
  - `ProbeInfo(duration_s, width, height, fps, has_audio)`, `FrameRef(t, path)`, `Segment(start, end, text, role="unknown")` with `.duration`, `Transcript(language, language_prob, translated, mode, covered, segments)` with `.covered_s`, `FrameInfo(t, kind, face_full, face_thumb, face_luma=None, face_sharpness=None)`, `Evidence(t, text)`, `Signal(name, value, evidence=[])`, `fmt_ts(t) -> str`
  - `vtt.parse_vtt(text) -> list[VttCue]`, `VttCue(start, end, speaker, text)`, `vtt.to_segments(cues) -> list[Segment]` (teacher = most frequent speaker; `Audio shared by …` → `media`; others → `child`)

- [ ] **Step 1: Write failing tests**

`tests/test_types.py`:
```python
from rater.types import Segment, Transcript, fmt_ts


def test_segment_duration_never_negative():
    assert Segment(5.0, 3.0, "x").duration == 0.0
    assert Segment(1.0, 3.5, "x").duration == 2.5


def test_transcript_covered_seconds():
    t = Transcript("en", 0.99, False, "windows", [(0, 60), (100, 160)], [])
    assert t.covered_s == 120


def test_fmt_ts():
    assert fmt_ts(None) == ""
    assert fmt_ts(65.4) == "01:05"
    assert fmt_ts(3725) == "1:02:05"
```
`tests/test_vtt.py`:
```python
from rater.vtt import parse_vtt, to_segments

SAMPLE = """WEBVTT

1
00:00:21.020 --> 00:00:22.820
Teacher One: Hello, Kid!

2
00:00:23.360 --> 00:00:24.159
Kid A: Hi, ma'am.

3
00:00:24.550 --> 00:00:26.919
Teacher One: Okay, who else wants to join now?

4
00:01:00.000 --> 00:01:05.000
Audio shared by Teacher One: The knight moves in an L shape.

5
00:01:06.000 --> 00:01:07.000
kid's iPhone: Me!
"""


def test_parse_vtt_reads_speaker_and_times():
    cues = parse_vtt(SAMPLE)
    assert len(cues) == 5
    assert cues[0].speaker == "Teacher One"
    assert cues[0].start == 21.02 and cues[0].end == 22.82
    assert cues[4].speaker == "kid's iPhone" and cues[4].text == "Me!"


def test_to_segments_roles():
    segs = to_segments(parse_vtt(SAMPLE))
    assert [s.role for s in segs] == ["teacher", "child", "teacher", "media", "child"]
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_types.py tests/test_vtt.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rater'`.

- [ ] **Step 3: Implement `rater/types.py`**

```python
"""Plain data types passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Role = Literal["teacher", "child", "media", "unknown"]
FrameKind = Literal["share", "speaker", "camera_off", "other"]
Rating = Literal["Poor", "Average", "Good", "Excellent"]
RATINGS: tuple[Rating, ...] = ("Poor", "Average", "Good", "Excellent")


@dataclass
class ProbeInfo:
    duration_s: float
    width: int
    height: int
    fps: float
    has_audio: bool


@dataclass
class FrameRef:
    t: float
    path: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    role: Role = "unknown"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class Transcript:
    language: str
    language_prob: float
    translated: bool
    mode: Literal["full", "windows"]
    covered: list[tuple[float, float]]
    segments: list[Segment]

    @property
    def covered_s(self) -> float:
        return float(sum(b - a for a, b in self.covered))


@dataclass
class FrameInfo:
    t: float
    kind: FrameKind
    face_full: bool
    face_thumb: bool
    face_luma: float | None = None
    face_sharpness: float | None = None


@dataclass
class Evidence:
    t: float | None
    text: str


@dataclass
class Signal:
    name: str
    value: float | None
    evidence: list[Evidence] = field(default_factory=list)


def fmt_ts(t: float | None) -> str:
    if t is None:
        return ""
    t = int(round(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
```

- [ ] **Step 4: Implement `rater/vtt.py`**

```python
"""Zoom WebVTT parsing. Used ONLY by validation scripts, never at inference."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .types import Segment

_TS = re.compile(r"(\d+):(\d{2}):(\d{2}\.\d+)\s*-->\s*(\d+):(\d{2}):(\d{2}\.\d+)")
_SPK = re.compile(r"^([^:]{1,60}):\s*(.*)$", re.S)
AUDIO_SHARED = "Audio shared by"


@dataclass
class VttCue:
    start: float
    end: float
    speaker: str
    text: str


def _sec(h: str, m: str, s: str) -> float:
    return round(int(h) * 3600 + int(m) * 60 + float(s), 3)


def parse_vtt(text: str) -> list[VttCue]:
    cues: list[VttCue] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [ln for ln in block.strip().split("\n") if ln.strip()]
        for i, ln in enumerate(lines):
            m = _TS.search(ln)
            if not m:
                continue
            body = " ".join(lines[i + 1:]).strip()
            sm = _SPK.match(body)
            speaker, words = (sm.group(1).strip(), sm.group(2).strip()) if sm else ("?", body)
            cues.append(VttCue(_sec(*m.group(1, 2, 3)), _sec(*m.group(4, 5, 6)), speaker, words))
            break
    return cues


def to_segments(cues: list[VttCue]) -> list[Segment]:
    live = Counter(c.speaker for c in cues if not c.speaker.startswith(AUDIO_SHARED))
    teacher = live.most_common(1)[0][0] if live else None
    out = []
    for c in cues:
        role = "media" if c.speaker.startswith(AUDIO_SHARED) else ("teacher" if c.speaker == teacher else "child")
        out.append(Segment(c.start, c.end, c.text, role))
    return out
```

- [ ] **Step 5: Run tests, verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_types.py tests/test_vtt.py -v`
Expected: 5 passed.

- [ ] **Step 6: Commit**

```bash
git add rater/__init__.py rater/types.py rater/vtt.py tests/test_types.py tests/test_vtt.py
git commit -m "feat: core pipeline types and Zoom VTT parser for validation"
```

---

### Task 3: Media — probe, audio, keyframes

**Files:**
- Create: `rater/media.py`
- Test: `tests/test_media.py`, `tests/conftest.py`

**Interfaces:**
- Consumes: `ProbeInfo`, `FrameRef` (Task 2)
- Produces: `MediaError(RuntimeError)`, `probe(video: Path) -> ProbeInfo`, `extract_audio(video: Path, out_wav: Path) -> Path`, `load_wav(path: Path) -> np.ndarray` (float32, 16 kHz mono, −1..1), `extract_frames(video: Path, out_dir: Path, every_s=6.0, width=960, max_frames=900) -> list[FrameRef]`, `SR = 16000`

- [ ] **Step 1: Write failing tests** (`tests/conftest.py` makes synthetic videos with ffmpeg)

`tests/conftest.py`:
```python
import subprocess
from pathlib import Path

import pytest


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def synth_video(tmp_path_factory) -> Path:
    """20 s test pattern with a 440 Hz tone, keyframe every 2 s."""
    p = tmp_path_factory.mktemp("media") / "synth.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=640x360:rate=10", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "20", "-c:v", "libx264", "-g", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p))
    return p


@pytest.fixture(scope="session")
def silent_video(tmp_path_factory) -> Path:
    """10 s video with no audio stream at all."""
    p = tmp_path_factory.mktemp("media") / "noaudio.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "10", "-c:v", "libx264", "-g", "10",
            "-pix_fmt", "yuv420p", "-an", str(p))
    return p
```
`tests/test_media.py`:
```python
import numpy as np
import pytest

from rater.media import MediaError, extract_audio, extract_frames, load_wav, probe


def test_probe_reads_duration_and_audio(synth_video, silent_video):
    info = probe(synth_video)
    assert 19.5 < info.duration_s < 20.5 and info.width == 640 and info.has_audio
    assert probe(silent_video).has_audio is False


def test_probe_rejects_non_video(tmp_path):
    bad = tmp_path / "x.mp4"; bad.write_text("not a video")
    with pytest.raises(MediaError):
        probe(bad)


def test_extract_audio_is_16k_mono(synth_video, tmp_path):
    a = load_wav(extract_audio(synth_video, tmp_path / "a.wav"))
    assert a.dtype == np.float32 and 19.0 < len(a) / 16000 < 20.5 and np.abs(a).max() > 0.05


def test_extract_frames_thins_keyframes(synth_video, tmp_path):
    frames = extract_frames(synth_video, tmp_path / "f", every_s=6.0, width=320)
    ts = [f.t for f in frames]
    assert 3 <= len(frames) <= 4
    assert all(b - a >= 5.9 for a, b in zip(ts, ts[1:]))


def test_extract_frames_caps_count(synth_video, tmp_path):
    assert len(extract_frames(synth_video, tmp_path / "g", every_s=0.1, width=160, max_frames=5)) == 5
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_media.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rater.media'`.

- [ ] **Step 3: Implement `rater/media.py`**

```python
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
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_media.py -v`
Expected: 5 passed. If `test_extract_frames_thins_keyframes` finds 0 frames, ffmpeg's `select` quoting is wrong for this build: print `p.stderr` and fix the filter string (the comma inside `gte(...)` must stay protected by the single quotes).

- [ ] **Step 5: Commit**

```bash
git add rater/media.py tests/conftest.py tests/test_media.py
git commit -m "feat: ffmpeg media stage (probe, 16k audio, thinned keyframes)"
```

---

### Task 4: ASR — window planning, pause splitting, faster-whisper wrapper

**Files:**
- Create: `rater/asr.py`
- Test: `tests/test_asr.py`

**Interfaces:**
- Consumes: `Segment`, `Transcript` (Task 2), `SR` (Task 3)
- Produces: `plan_windows(duration_s, budget_s, head_s=720, tail_s=600, win_s=120) -> list[tuple[float,float]]`, `split_on_pauses(words: list[tuple[float,float,str]], pause_s=0.4) -> list[Segment]`, `class Transcriber(model_size, cpu_threads)` with `.transcribe(audio: np.ndarray, budget_s: float, on_progress: Callable[[float],None] | None = None) -> Transcript`

- [ ] **Step 1: Write failing tests**

```python
from rater.asr import plan_windows, split_on_pauses


def test_plan_windows_short_class_is_full():
    assert plan_windows(1800, budget_s=3600) == [(0.0, 1800)]


def test_plan_windows_long_class_stays_in_budget():
    w = plan_windows(5400, budget_s=2400)
    total = sum(b - a for a, b in w)
    assert total <= 2400 + 1e-6
    assert w[0][0] == 0.0 and w[-1][1] == 5400          # opening and closing always covered
    assert all(a < b for a, b in w)
    assert all(w[i][1] <= w[i + 1][0] for i in range(len(w) - 1))  # no overlaps, in order


def test_plan_windows_tiny_budget_keeps_head_and_tail():
    w = plan_windows(3600, budget_s=600)
    assert w[0][0] == 0.0 and w[-1][1] == 3600 and sum(b - a for a, b in w) <= 600 + 1e-6


def test_split_on_pauses_separates_reply():
    words = [(0.0, 0.3, " Arjun,"), (0.35, 0.6, " where"), (0.65, 0.9, " can"), (0.95, 1.2, " it"), (1.25, 1.5, " go?"),
             (2.1, 2.4, " F3"), (2.45, 2.7, " ma'am.")]
    segs = split_on_pauses(words)
    assert [s.text for s in segs] == ["Arjun, where can it go?", "F3 ma'am."]
    assert segs[1].start == 2.1 and segs[1].end == 2.7
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_asr.py -v` → FAIL (`No module named 'rater.asr'`).

- [ ] **Step 3: Implement `rater/asr.py`**

```python
"""Speech-to-text with faster-whisper on CPU, with a time budget."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .media import SR
from .types import Segment, Transcript


def plan_windows(duration_s: float, budget_s: float, head_s: float = 720.0, tail_s: float = 600.0,
                 win_s: float = 120.0) -> list[tuple[float, float]]:
    """Time ranges to transcribe. Whole class if it fits the budget; otherwise the opening,
    the closing and evenly spaced middle windows, never exceeding the budget."""
    if duration_s <= budget_s:
        return [(0.0, duration_s)]
    head = min(head_s, budget_s * 0.4)
    tail = min(tail_s, budget_s * 0.35)
    windows = [(0.0, head)]
    lo, hi = head, duration_s - tail
    n = int(max(0.0, budget_s - head - tail) // win_s)
    if n > 0 and hi - lo > win_s:
        gap = (hi - lo) / n
        for i in range(n):
            c = lo + gap * (i + 0.5)
            windows.append((max(lo, c - win_s / 2), min(hi, c + win_s / 2)))
    windows.append((duration_s - tail, duration_s))
    return windows


def _mk(ws: list[tuple[float, float, str]]) -> Segment:
    return Segment(ws[0][0], ws[-1][1], "".join(w[2] for w in ws).strip())


def split_on_pauses(words: list[tuple[float, float, str]], pause_s: float = 0.4) -> list[Segment]:
    segs: list[Segment] = []
    cur: list[tuple[float, float, str]] = []
    for w in words:
        if cur and w[0] - cur[-1][1] >= pause_s:
            segs.append(_mk(cur))
            cur = []
        cur.append(w)
    if cur:
        segs.append(_mk(cur))
    return segs


class Transcriber:
    def __init__(self, model_size: str = "small", cpu_threads: int = 2):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=cpu_threads)

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        # info is computed eagerly; the segment generator is never consumed, so no decoding cost.
        _, info = self.model.transcribe(audio[: SR * 600], vad_filter=True, language=None,
                                        language_detection_segments=3)
        return info.language, float(info.language_probability)

    def transcribe(self, audio: np.ndarray, budget_s: float,
                   on_progress: Callable[[float], None] | None = None) -> Transcript:
        duration = len(audio) / SR
        lang, prob = self.detect_language(audio)
        translate = lang != "en" and prob >= 0.5
        windows = plan_windows(duration, budget_s)
        total = sum(b - a for a, b in windows) or 1.0
        done, segments = 0.0, []
        for a, b in windows:
            chunk = audio[int(a * SR): int(b * SR)]
            segs, _ = self.model.transcribe(
                chunk, language=lang if translate else "en", task="translate" if translate else "transcribe",
                vad_filter=True, word_timestamps=True, beam_size=1, condition_on_previous_text=False)
            for s in segs:
                words = [(a + w.start, a + w.end, w.word) for w in (s.words or [])]
                segments.extend(split_on_pauses(words) if words else [Segment(a + s.start, a + s.end, s.text.strip())])
                if on_progress:
                    on_progress(min(1.0, (done + s.end) / total))
            done += b - a
        return Transcript(lang, prob, translate, "full" if len(windows) == 1 else "windows", windows, segments)
```

- [ ] **Step 4: Run unit tests and the mock-class check**

Run: `.venv/Scripts/python -m pytest tests/test_asr.py -v` → 4 passed.
Then: `.venv/Scripts/python -c "from rater.asr import Transcriber; from rater.media import *; from pathlib import Path; import tempfile; d=Path(tempfile.mkdtemp()); a=load_wav(extract_audio(Path('mock/mock_class.mp4'), d/'a.wav')); t=Transcriber('base',2).transcribe(a, 3600); print(t.language, t.mode, len(t.segments)); print(t.segments[0].text)"`
Expected: `en full <n≥15>` and the first line contains "Hello everyone".

- [ ] **Step 5: Commit**

```bash
git add rater/asr.py tests/test_asr.py
git commit -m "feat: budgeted faster-whisper transcription with pause splitting"
```

---

### Task 5: Speakers — teacher / child / media labelling

**Files:**
- Create: `rater/speakers.py`
- Test: `tests/test_speakers.py`

**Interfaces:**
- Consumes: `Segment` (Task 2), `SR` (Task 3)
- Produces: `MIN_EMBED_S = 0.5`, `MAX_EMBED_S = 6.0`, `class SpeakerEmbedder(model_path, threads)` with `.embed(samples) -> np.ndarray`, `embed_segments(audio, segments, embedder) -> dict[int, np.ndarray]`, `assign_roles(segments, embeddings, teacher_sim=0.5, cluster_threshold=0.6) -> None` (mutates `Segment.role`), `speaker_model_path(name) -> str`

- [ ] **Step 1: Write failing tests** (synthetic embeddings, no model)

```python
import numpy as np

from rater.speakers import assign_roles
from rater.types import Segment

rng = np.random.default_rng(0)


def _vec(axis: int, noise: float = 0.05) -> np.ndarray:
    v = np.zeros(16); v[axis] = 1.0
    return v + rng.normal(0, noise, 16)


def test_dominant_voice_is_teacher_others_children():
    segs, emb = [], {}
    for i in range(30):                       # teacher: many 3 s segments on axis 0
        segs.append(Segment(i * 10, i * 10 + 3, "t")); emb[len(segs) - 1] = _vec(0)
    for i in range(10):                       # children: short segments on axes 1-3
        segs.append(Segment(i * 10 + 4, i * 10 + 4.8, "c")); emb[len(segs) - 1] = _vec(1 + i % 3)
    assign_roles(segs, emb)
    assert [s.role for s in segs[:30]] == ["teacher"] * 30
    assert [s.role for s in segs[30:]] == ["child"] * 10


def test_long_non_teacher_cluster_is_media():
    segs, emb = [], {}
    for i in range(30):
        segs.append(Segment(i * 20, i * 20 + 4, "t")); emb[len(segs) - 1] = _vec(0)
    for i in range(12):                       # a narrated video: long segments, one other voice
        segs.append(Segment(1000 + i * 8, 1000 + i * 8 + 7, "v")); emb[len(segs) - 1] = _vec(5)
    assign_roles(segs, emb)
    assert {s.role for s in segs[30:]} == {"media"}


def test_unembedded_segments_are_unknown_and_too_few_means_all_unknown():
    segs = [Segment(0, 0.3, "ok"), Segment(1, 4, "a"), Segment(5, 8, "b")]
    assign_roles(segs, {1: _vec(0), 2: _vec(0)})
    assert [s.role for s in segs] == ["unknown"] * 3
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_speakers.py -v` → FAIL (`No module named 'rater.speakers'`).

- [ ] **Step 3: Implement `rater/speakers.py`**

```python
"""Who is speaking: the dominant voice is the teacher; long other-voice clusters are media."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .media import SR
from .types import Segment

MIN_EMBED_S = 0.5
MAX_EMBED_S = 6.0
MIN_EMBEDDINGS = 3
SPEAKER_REPO = "csukuangfj/speaker-embedding-models"


def speaker_model_path(name: str = "wespeaker_en_voxceleb_resnet34_LM.onnx") -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(SPEAKER_REPO, name)


class SpeakerEmbedder:
    def __init__(self, model_path: str, threads: int = 2):
        import sherpa_onnx
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model_path, num_threads=threads, debug=False, provider="cpu")
        if not cfg.validate():
            raise ValueError(f"Invalid speaker model: {model_path}")
        self._ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def embed(self, samples: np.ndarray) -> np.ndarray:
        st = self._ex.create_stream()
        st.accept_waveform(sample_rate=SR, waveform=np.ascontiguousarray(samples, dtype=np.float32))
        st.input_finished()
        return np.asarray(self._ex.compute(st), dtype=np.float32)


def embed_segments(audio: np.ndarray, segments: list[Segment], embedder: SpeakerEmbedder) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for i, s in enumerate(segments):
        if s.duration < MIN_EMBED_S:
            continue
        mid, half = (s.start + s.end) / 2, min(s.duration, MAX_EMBED_S) / 2
        chunk = audio[max(0, int((mid - half) * SR)): int((mid + half) * SR)]
        if len(chunk) >= int(MIN_EMBED_S * SR * 0.9):
            out[i] = embedder.embed(chunk)
    return out


def assign_roles(segments: list[Segment], embeddings: dict[int, np.ndarray],
                 teacher_sim: float = 0.5, cluster_threshold: float = 0.6) -> None:
    for s in segments:
        s.role = "unknown"
    idx = sorted(embeddings)
    if len(idx) < MIN_EMBEDDINGS:
        return
    from sklearn.cluster import AgglomerativeClustering

    X = np.stack([embeddings[i] for i in idx]).astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=cluster_threshold).fit_predict(X)
    dur: dict[int, float] = defaultdict(float)
    for i, lab in zip(idx, labels):
        dur[lab] += segments[i].duration
    teacher = max(dur, key=dur.get)
    centroid = X[labels == teacher].mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-12
    sims = X @ centroid
    media = set()
    for lab in set(labels) - {teacher}:
        d = [segments[i].duration for i, l2 in zip(idx, labels) if l2 == lab]
        if sum(d) >= 60 and float(np.median(d)) >= 4.0:
            media.add(lab)
    for i, lab, sim in zip(idx, labels, sims):
        segments[i].role = "teacher" if sim >= teacher_sim else ("media" if lab in media else "child")
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_speakers.py -v` → 3 passed.

- [ ] **Step 5: Mock-class check** (two TTS voices should split)

Run: `.venv/Scripts/python -c "from rater.asr import Transcriber; from rater.media import *; from rater.speakers import *; from pathlib import Path; import tempfile; d=Path(tempfile.mkdtemp()); a=load_wav(extract_audio(Path('mock/mock_class.mp4'), d/'a.wav')); t=Transcriber('base',2).transcribe(a,3600); e=embed_segments(a,t.segments,SpeakerEmbedder(speaker_model_path())); assign_roles(t.segments,e); [print(s.role, s.text[:50]) for s in t.segments]"`
Expected: lines spoken by the teacher voice are `teacher`, student lines are `child`. A couple of mistakes on very short lines are acceptable.

- [ ] **Step 6: Commit**

```bash
git add rater/speakers.py tests/test_speakers.py
git commit -m "feat: teacher/child/media speaker labelling from voice embeddings"
```

---

### Task 6: Vision — frame kind, faces, lighting, sharpness

**Files:**
- Create: `rater/vision.py`
- Test: `tests/test_vision.py`

**Interfaces:**
- Consumes: `FrameRef`, `FrameInfo` (Task 2)
- Produces: `classify_frame(gray: np.ndarray, faces: list[Face]) -> FrameKind`, `Face = tuple[int,int,int,int,float]` (x, y, w, h, score), `face_metrics(gray, face) -> tuple[float|None, float|None]`, `class FaceDetector(model_path)` with `.detect(bgr) -> list[Face]`, `analyse_frame(bgr, detector) -> tuple[FrameKind, bool, bool, float|None, float|None]`, `run_vision(frames: list[FrameRef], detector) -> list[FrameInfo]`, `yunet_path() -> str`, `THUMB_ROI = (0.75, 0.0, 1.0, 0.25)`

- [ ] **Step 1: Write failing tests** (synthetic images; detector faked)

```python
import cv2
import numpy as np

from rater.vision import analyse_frame, classify_frame, face_metrics


def _camera_off() -> np.ndarray:
    g = np.full((540, 960), 25, np.uint8)
    cv2.putText(g, "Teacher Name", (380, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 235, 2)
    return g


def _share() -> np.ndarray:
    g = np.full((540, 960), 240, np.uint8)
    for k in range(8):
        for j in range(8):
            if (k + j) % 2:
                g[30 + k * 60: 90 + k * 60, 240 + j * 60: 300 + j * 60] = 90
    return g


def test_camera_off_tile():
    assert classify_frame(_camera_off(), []) == "camera_off"


def test_shared_board_is_share():
    assert classify_frame(_share(), []) == "share"


def test_big_face_is_speaker():
    assert classify_frame(np.full((540, 960), 120, np.uint8), [(400, 150, 200, 240, 0.9)]) == "speaker"


def test_face_metrics_brightness_and_sharpness():
    g = np.full((540, 960), 30, np.uint8)
    g[100:300, 100:300] = 200
    luma, sharp = face_metrics(g, (100, 100, 200, 200, 0.9))
    assert luma == 200 and sharp == 0.0
    assert face_metrics(g, (0, 0, 3, 3, 0.9)) == (None, None)


class _FakeDet:
    def __init__(self, faces): self.faces = faces
    def detect(self, bgr): return self.faces


def test_analyse_frame_thumbnail_face():
    bgr = cv2.cvtColor(_share(), cv2.COLOR_GRAY2BGR)
    kind, full, thumb, luma, sharp = analyse_frame(bgr, _FakeDet([(860, 20, 40, 48, 0.8)]))
    assert kind == "share" and not full and thumb and luma is not None
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_vision.py -v` → FAIL (`No module named 'rater.vision'`).

- [ ] **Step 3: Implement `rater/vision.py`**

```python
"""Per-frame screen state and teacher-on-camera checks (OpenCV YuNet)."""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from .types import FrameInfo, FrameKind, FrameRef

Face = tuple[int, int, int, int, float]
THUMB_ROI = (0.75, 0.0, 1.0, 0.25)       # Zoom's active-speaker thumbnail during screen share
BIG_FACE_FRAC = 0.02


def yunet_path() -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")


class FaceDetector:
    def __init__(self, model_path: str, score: float = 0.6):
        self._det = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score, 0.3, 5000)

    def detect(self, bgr: np.ndarray) -> list[Face]:
        h, w = bgr.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(bgr)
        if faces is None:
            return []
        return [(int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[14])) for f in faces]


def classify_frame(gray: np.ndarray, faces: list[Face]) -> FrameKind:
    h, w = gray.shape
    if any(fw * fh >= BIG_FACE_FRAC * h * w for (_, _, fw, fh, _) in faces):
        return "speaker"
    bright_frac = float((gray > 170).mean())
    if gray.mean() < 45 and bright_frac < 0.03:
        return "camera_off"
    edges = float(cv2.Canny(gray, 80, 160).mean()) / 255.0
    if edges > 0.02 or bright_frac > 0.25:
        return "share"
    return "other"


def face_metrics(gray: np.ndarray, face: Face) -> tuple[float | None, float | None]:
    x, y, w, h, _ = face
    x0, y0 = max(0, x), max(0, y)
    crop = gray[y0: y0 + max(0, h), x0: x0 + max(0, w)]
    if crop.size < 64:
        return None, None
    small = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    return float(np.median(crop)), float(cv2.Laplacian(small, cv2.CV_64F).var())


def _in_thumb(face: Face, w: int, h: int) -> bool:
    cx, cy = face[0] + face[2] / 2, face[1] + face[3] / 2
    x0, y0, x1, y1 = THUMB_ROI
    return x0 * w <= cx <= x1 * w and y0 * h <= cy <= y1 * h


def analyse_frame(bgr: np.ndarray, detector) -> tuple[FrameKind, bool, bool, float | None, float | None]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    faces = detector.detect(bgr)
    kind = classify_frame(gray, faces)
    big = [f for f in faces if f[2] * f[3] >= BIG_FACE_FRAC * h * w]
    thumb = [f for f in faces if f not in big and _in_thumb(f, w, h)]
    if not big and not thumb:            # second look: upscale the thumbnail corner
        x0, y0, x1, y1 = (int(THUMB_ROI[0] * w), int(THUMB_ROI[1] * h), int(THUMB_ROI[2] * w), int(THUMB_ROI[3] * h))
        roi = cv2.resize(bgr[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        thumb = [(x0 + f[0] // 2, y0 + f[1] // 2, f[2] // 2, f[3] // 2, f[4]) for f in detector.detect(roi)]
    best = max(big or thumb, key=lambda f: f[2] * f[3], default=None)
    luma, sharp = face_metrics(gray, best) if best else (None, None)
    return kind, bool(big), bool(thumb), luma, sharp


def run_vision(frames: list[FrameRef], detector, on_progress: Callable[[float], None] | None = None) -> list[FrameInfo]:
    out = []
    for k, fr in enumerate(frames):
        bgr = cv2.imread(fr.path)
        if bgr is None:
            continue
        kind, full, thumb, luma, sharp = analyse_frame(bgr, detector)
        out.append(FrameInfo(fr.t, kind, full, thumb, luma, sharp))
        if on_progress and k % 20 == 0:
            on_progress(k / max(1, len(frames)))
    return out
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_vision.py -v` → 6 passed.

- [ ] **Step 5: Commit**

```bash
git add rater/vision.py tests/test_vision.py
git commit -m "feat: frame classification and teacher face/lighting checks"
```

---

### Task 7: Text signals — phrases, names, lesson start

**Files:**
- Create: `rater/phrases.yaml`, `rater/textsig.py`
- Test: `tests/test_textsig.py`

**Interfaces:**
- Consumes: `Segment`, `Evidence` (Task 2)
- Produces: `PHRASES: dict` (loaded YAML), `hits(segments, kind, roles=("teacher",), t_from=None, t_to=None, extra: set[int] | None = None) -> list[tuple[int, Evidence]]` (index into `segments` + evidence), `names_addressed(segments) -> tuple[int, list[Evidence]]`, `lesson_start_min(segments, t0) -> tuple[float | None, list[Evidence]]`, `quote(text, n=60) -> str`

- [ ] **Step 1: Write `rater/phrases.yaml`**

```yaml
# Phrase lists (case-insensitive regex) and sentence-embedding prototypes.
greeting: ['\bhello\b', '\bhi\b', '\bhey\b', '\bgood (morning|afternoon|evening)\b', '\bhow are you\b', '\bwelcome\b']
rapport:
  - '\bhow (was|is) your (day|week|school|weekend|exam)\b'
  - '\bwhat did you (do|eat|play)\b'
  - '\bintroduce (yourself|yourselves)\b'
  - '\b(tell|say) (me|us) (your|about your) name\b'
  - '\bwhat is your name\b'
  - '\bwhich (class|grade|standard) (are you|do you)\b'
  - '\bwhere are you from\b'
  - '\bnew (student|friend|joinee|joiner)s?\b'
praise:
  - '\bvery good\b'
  - '\bwell done\b'
  - '\bexcellent\b'
  - '\bgreat\b'
  - '\bgood job\b'
  - '\bsuper\b'
  - '\bbrilliant\b'
  - '\bawesome\b'
  - '\bperfect\b'
  - '\bfantastic\b'
  - '\bamazing\b'
  - '\bgood (move|answer|try|thinking|work)\b'
  - '\bnice (move|job|try|answer|work)\b'
homework:
  - '\bhome ?works?\b'
  - '\bh\.? ?w\.?\b'
  - '\bassignments?\b'
  - '\bworksheets?\b'
  - '\bpractice (at|from) home\b'
  - '\b(solve|do|finish|complete|try) (these|those|the|all the)( \w+)? puzzles? (at home|before (the )?next class)\b'
recap:
  - '\btoday we (learn|learned|learnt|saw|studied|covered|discussed|did)\b'
  - '\bwhat did we learn\b'
  - '\b(recap|revise|revision|summary|summari[sz]e)\b'
  - "\\bin today'?s class\\b"
goodbye: ['\bbye\b', '\bsee you\b', '\bnext class\b', '\btake care\b', '\bgood ?night\b', '\bthank you\b']
chess_terms: [pawn, pawns, knight, knights, bishop, bishops, rook, rooks, queen, queens, king, kings, castle, castling,
  check, checkmate, mate, stalemate, board, square, squares, diagonal, puzzle, puzzles, opening, endgame,
  capture, captures, piece, pieces, fork, pin, skewer, move, moves, attack, defend, lichess, chess]
prototypes:
  rapport: ["how was your day", "what did you do at school today", "please introduce yourself",
            "tell us your name and which class you are in", "we have a new friend joining us today",
            "did you play any chess this week"]
  homework: ["for homework please solve these puzzles", "complete this assignment before the next class",
             "practice these at home and show me next time"]
name_stoplist: [okay, ok, yes, yeah, yep, no, nope, so, now, what, who, why, how, where, when, which, then, the, this,
  that, these, those, there, here, and, but, or, if, can, could, will, would, should, do, does, did, is, are, was,
  were, have, has, had, let, lets, please, thank, thanks, sorry, wait, right, alright, all, very, good, great, nice,
  super, excellent, perfect, correct, wrong, hello, hey, bye, sir, madam, maam, mam, teacher, everyone, everybody,
  guys, friends, children, kids, student, students, today, tomorrow, yesterday, monday, tuesday, wednesday,
  thursday, friday, saturday, sunday, january, february, march, april, may, june, july, august, september,
  october, november, december, king, queen, rook, bishop, knight, pawn, check, checkmate, mate, white, black,
  chess, lichess, zoom, google, hmm, mmm, umm, uh, oh, ah, wow, huh, one, two, three, four, five, six, seven, eight,
  nine, ten, first, second, next, last, just, also, again, because, like, maybe, actually, really, sure, fine,
  come, see, look, tell, say, try, think, know, listen, watch, move, take, give, put, show, open, turn, unmute,
  mute, camera, screen, board, puzzle, english, hindi, india, video, class, game, games, done, ready, not, you,
  we, they, he, she, it, my, your, our, their, his, her, its, me, us, them, him, anyone, someone, nobody,
  everything, nothing, something, again, after, before, both, each, even, every, more, most, other, same, such,
  only, own, too, any, few, many, much, some, well, yes, ma, mom, dad, brother, sister, friend, okay, done]
```

- [ ] **Step 2: Write failing tests**

```python
from rater.textsig import hits, lesson_start_min, names_addressed
from rater.types import Segment

T = "teacher"


def S(t, text, role=T):
    return Segment(t, t + 2, text, role)


def test_hits_respects_role_and_window():
    segs = [S(10, "Hello everyone!"), S(20, "hello ma'am", "child"), S(500, "Hi again")]
    found = hits(segs, "greeting", t_from=0, t_to=360)
    assert [i for i, _ in found] == [0]
    assert found[0][1].t == 10 and "Hello everyone" in found[0][1].text


def test_hits_extra_indices_from_semantic_matches():
    segs = [S(5, "Tell me something about your school today")]
    assert hits(segs, "rapport") == []
    assert [i for i, _ in hits(segs, "rapport", extra={0})] == [0]


def test_praise_ignores_plain_good():
    segs = [S(1, "good"), S(2, "Very good, Riya!"), S(3, "okay good")]
    assert [i for i, _ in hits(segs, "praise")] == [1]


def test_names_addressed_counts_distinct_repeated_vocatives():
    segs = [S(1, "Riya, can you tell me?"), S(5, "Very good Riya."), S(9, "Arjun, your turn."),
            S(12, "Yes Arjun!"), S(15, "Okay, now look."), S(18, "Kabir, once?")]
    n, ev = names_addressed(segs)
    assert n == 2                                    # Kabir only once -> not counted; Okay is stoplisted
    assert {e.text.split()[0].strip(",.!?") for e in ev} >= {"Riya", "Arjun"}


def test_names_addressed_merges_misspellings():
    segs = [S(1, "Kavish, go."), S(3, "Yes Kavish."), S(5, "Kaavish, again?"), S(7, "Good Kaavish.")]
    assert names_addressed(segs)[0] == 1


def test_lesson_start_detects_first_dense_chess_talk():
    segs = [S(0, "Hello, how was your day?"), S(60, "Did you eat?"),
            S(200, "The knight moves in an L shape on the board."), S(230, "The bishop moves diagonally. Check!")]
    v, ev = lesson_start_min(segs, t0=0)
    assert abs(v - 200 / 60) < 0.01 and ev[0].t == 200


def test_lesson_start_none_without_chess():
    assert lesson_start_min([S(0, "Hello")], t0=0)[0] is None
```

- [ ] **Step 3: Run tests, verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_textsig.py -v` → FAIL (`No module named 'rater.textsig'`).

- [ ] **Step 4: Implement `rater/textsig.py`**

```python
"""Wording-based evidence: phrase hits, children called by name, when the lesson starts."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import yaml

from .types import Evidence, Segment

PHRASES = yaml.safe_load((Path(__file__).with_name("phrases.yaml")).read_text(encoding="utf-8"))
_STOP = {w.lower() for w in PHRASES["name_stoplist"]}
_CHESS = {w.lower() for w in PHRASES["chess_terms"]}
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_VOC = [
    re.compile(r"(?:^|[.!?]\s+)([A-Z][a-z]{2,})\s*[,?!]"),   # "Riya, …" at the start of a sentence
    re.compile(r"\b(?:yes|okay|ok|good|very good|thank you|thanks|hi|hello|bye|well done|excellent|great|come on)\s*,?\s+([A-Z][a-z]{2,})\b", re.I),
    re.compile(r",\s*([A-Z][a-z]{2,})\s*[?.!]?\s*$"),
]


@lru_cache(maxsize=None)
def _compiled(kind: str) -> list[re.Pattern]:
    return [re.compile(p, re.I) for p in PHRASES[kind]]


def quote(text: str, n: int = 60) -> str:
    text = " ".join(text.split())
    return f"“{text if len(text) <= n else text[: n - 1].rstrip() + '…'}”"


def hits(segments: list[Segment], kind: str, roles: tuple[str, ...] = ("teacher",), t_from: float | None = None,
         t_to: float | None = None, extra: set[int] | None = None) -> list[tuple[int, Evidence]]:
    pats = _compiled(kind)
    out = []
    for i, s in enumerate(segments):
        if s.role not in roles or (t_from is not None and s.start < t_from) or (t_to is not None and s.start > t_to):
            continue
        if any(p.search(s.text) for p in pats) or (extra is not None and i in extra):
            out.append((i, Evidence(s.start, quote(s.text))))
    return out


def _canon(names: list[str]) -> dict[str, str]:
    canon: dict[str, str] = {}
    reps: list[str] = []
    for n in sorted(set(names), key=lambda x: (-names.count(x), x)):
        match = next((r for r in reps if SequenceMatcher(None, n.lower(), r.lower()).ratio() >= 0.8), None)
        canon[n] = match or n
        if match is None:
            reps.append(n)
    return canon


def names_addressed(segments: list[Segment]) -> tuple[int, list[Evidence]]:
    found: list[tuple[str, Segment]] = []
    for s in segments:
        if s.role != "teacher":
            continue
        for pat in _VOC:
            for m in pat.finditer(s.text):
                name = m.group(1)
                if name.lower() not in _STOP and name.isalpha():
                    found.append((name, s))
    canon = _canon([n for n, _ in found])
    counts: dict[str, list[Segment]] = {}
    for n, s in found:
        counts.setdefault(canon[n], []).append(s)
    kept = {n: ss for n, ss in counts.items() if len(ss) >= 2}
    ev = [Evidence(ss[0].start, f"{n} — {quote(ss[0].text, 50)}") for n, ss in sorted(kept.items(), key=lambda kv: kv[1][0].start)]
    return len(kept), ev


def lesson_start_min(segments: list[Segment], t0: float, window_s: float = 60.0, cap_min: float = 8.0) -> tuple[float | None, list[Evidence]]:
    marks = []
    for s in segments:
        terms = [w for w in _WORD.findall(s.text.lower()) if w in _CHESS]
        marks.extend((s.start, w, s) for w in terms)
    marks.sort(key=lambda m: m[0])
    for k, (t, _, seg) in enumerate(marks):
        win = [m for m in marks[k:] if m[0] <= t + window_s]
        if len(win) >= 3 and len({m[1] for m in win}) >= 2:
            return min(cap_min, max(0.0, (t - t0) / 60.0)), [Evidence(t, quote(seg.text))]
    return None, []
```

- [ ] **Step 5: Run tests, verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_textsig.py -v` → 7 passed.

- [ ] **Step 6: Commit**

```bash
git add rater/phrases.yaml rater/textsig.py tests/test_textsig.py
git commit -m "feat: wording-based evidence (phrases, names, lesson start)"
```

---

### Task 8: Semantic matcher (local sentence embeddings)

**Files:**
- Create: `rater/semantic.py`
- Test: `tests/test_semantic.py`

**Interfaces:**
- Produces: `class SemanticMatcher(embed_fn, prototypes: dict[str, list[str]], threshold=0.78)` with `.match_indices(segments, kind, roles=("teacher",), t_from=None, t_to=None) -> set[int]`; `fastembed_fn(model="BAAI/bge-small-en-v1.5") -> Callable[[list[str]], np.ndarray]`

- [ ] **Step 1: Write failing test** (fake embedder: bag of words over a tiny vocabulary)

```python
import numpy as np

from rater.semantic import SemanticMatcher
from rater.types import Segment

VOCAB = ["school", "day", "homework", "puzzle", "knight", "name"]


def fake_embed(texts):
    return np.array([[t.lower().count(w) + 1e-3 for w in VOCAB] for t in texts], dtype=np.float32)


def test_match_indices_by_similarity():
    m = SemanticMatcher(fake_embed, {"rapport": ["how was school today"], "homework": ["homework puzzle"]}, threshold=0.9)
    segs = [Segment(0, 2, "Tell me about your school", "teacher"), Segment(3, 5, "The knight jumps", "teacher"),
            Segment(6, 8, "school school", "child")]
    assert m.match_indices(segs, "rapport") == {0}
    assert m.match_indices(segs, "homework") == set()
```

- [ ] **Step 2: Run, verify fail** → `.venv/Scripts/python -m pytest tests/test_semantic.py -v` FAIL.

- [ ] **Step 3: Implement `rater/semantic.py`**

```python
"""Meaning-based phrase spotting with a small local embedding model (no external API)."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .types import Segment

EmbedFn = Callable[[list[str]], np.ndarray]


def _norm(m: np.ndarray) -> np.ndarray:
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)


class SemanticMatcher:
    def __init__(self, embed_fn: EmbedFn, prototypes: dict[str, list[str]], threshold: float = 0.78):
        self._embed = embed_fn
        self._proto = {k: _norm(np.asarray(embed_fn(v), dtype=np.float32)) for k, v in prototypes.items()}
        self.threshold = threshold

    def match_indices(self, segments: list[Segment], kind: str, roles: tuple[str, ...] = ("teacher",),
                      t_from: float | None = None, t_to: float | None = None) -> set[int]:
        idx = [i for i, s in enumerate(segments) if s.role in roles and len(s.text.split()) >= 3
               and (t_from is None or s.start >= t_from) and (t_to is None or s.start <= t_to)]
        if not idx:
            return set()
        E = _norm(np.asarray(self._embed([segments[i].text for i in idx]), dtype=np.float32))
        sims = (E @ self._proto[kind].T).max(axis=1)
        return {i for i, s in zip(idx, sims) if s >= self.threshold}


def fastembed_fn(model: str = "BAAI/bge-small-en-v1.5") -> EmbedFn:
    from fastembed import TextEmbedding
    te = TextEmbedding(model)
    return lambda texts: np.asarray(list(te.embed(texts)), dtype=np.float32)
```

- [ ] **Step 4: Run, verify pass** → 1 passed.

- [ ] **Step 5: Commit**

```bash
git add rater/semantic.py tests/test_semantic.py
git commit -m "feat: local sentence-embedding matcher for rapport and homework"
```

---

### Task 9: Signals — all 23 measurements

**Files:**
- Create: `rater/prosody.py`, `rater/signals.py`
- Test: `tests/test_signals.py`, `tests/test_prosody.py`

**Interfaces:**
- Consumes: Tasks 2, 7, 8
- Produces:
  - `prosody.pitch_var_st(audio, segments) -> float | None`, `prosody.loudness_var_db(audio, segments) -> float | None`, `prosody.clip_fraction(audio) -> float`
  - `signals.turns(segments, gap_s=1.5) -> list[Segment]`
  - `signals.compute_signals(transcript, frames, audio, semantic=None) -> dict[str, Signal]` returning exactly the 23 names of spec §6.6: `open_greeting, open_child_turns, open_rapport, lesson_start_min, turn_switches_pm, child_talk_share, names_addressed, questions_pm, answered_q_rate, child_spread, praise_pm, pitch_var_st, loudness_var_db, teacher_wpm, homework, close_recap, close_goodbye, teacher_face_pct, camera_off_pct, face_luma, face_sharpness, dead_air_pct, audio_clip_pct`
  - `signals.SIGNAL_NAMES: tuple[str, ...]` (that list, in that order)

- [ ] **Step 1: Write failing tests**

`tests/test_prosody.py`:
```python
import numpy as np

from rater.prosody import clip_fraction, loudness_var_db, pitch_var_st
from rater.types import Segment

SR = 16000


def tone(freqs, seconds_each=1.0, amp=0.3):
    t = np.arange(int(SR * seconds_each)) / SR
    return np.concatenate([amp * np.sin(2 * np.pi * f * t) for f in freqs]).astype(np.float32)


def test_pitch_variation_higher_for_lively_voice():
    flat = tone([200] * 6); lively = tone([150, 260, 180, 300, 160, 240])
    seg = [Segment(0, 6, "x", "teacher")]
    assert pitch_var_st(lively, seg) > pitch_var_st(flat, seg) + 2


def test_loudness_variation():
    a = np.concatenate([tone([200], 2, 0.05), tone([200], 2, 0.5)])
    segs = [Segment(0, 2, "a", "teacher"), Segment(2, 4, "b", "teacher")]
    assert loudness_var_db(a, segs) > 5


def test_clip_fraction():
    a = np.zeros(1000, np.float32); a[:10] = 1.0
    assert clip_fraction(a) == 0.01
```
`tests/test_signals.py`:
```python
import numpy as np

from rater.signals import SIGNAL_NAMES, compute_signals, turns
from rater.types import FrameInfo, Segment, Transcript


def seg(t, d, text, role):
    return Segment(t, t + d, text, role)


def class_transcript():
    s = [seg(5, 3, "Hello everyone, good evening!", "teacher"), seg(9, 1, "Hello ma'am", "child"),
         seg(11, 3, "Riya, how was your day?", "teacher"), seg(15, 2, "Good ma'am", "child"),
         seg(18, 3, "Very good Riya. Arjun, introduce yourself?", "teacher"), seg(22, 2, "I am Arjun", "child"),
         seg(25, 3, "Welcome Arjun! Yes Arjun.", "teacher"),
         seg(400, 4, "The knight moves in an L shape on the board.", "teacher"),
         seg(405, 4, "The bishop moves diagonally, check!", "teacher"),
         seg(410, 3, "Riya, where can the knight go?", "teacher"), seg(414, 1, "F3", "child"),
         seg(420, 2, "Well done!", "teacher"),
         seg(1700, 3, "Today we learned the knight fork.", "teacher"),
         seg(1720, 4, "For homework solve the five puzzles before the next class.", "teacher"),
         seg(1790, 2, "Bye bye, see you in the next class!", "teacher"), seg(1793, 1, "Bye ma'am", "child")]
    return Transcript("en", 0.99, False, "full", [(0, 1800)], s)


def frames():
    return [FrameInfo(t, "speaker" if t < 60 else "share", t < 60, t >= 60, 150.0, 40.0) for t in range(0, 1800, 6)]


def test_turns_merge_same_role():
    out = turns([seg(0, 1, "a", "teacher"), seg(1.5, 1, "b", "teacher"), seg(3, 1, "c", "child")])
    assert [(t.role, t.text) for t in out] == [("teacher", "a b"), ("child", "c")]


def test_compute_signals_full_class():
    audio = (0.1 * np.sin(2 * np.pi * 200 * np.arange(16000 * 1800) / 16000)).astype(np.float32)
    sig = compute_signals(class_transcript(), frames(), audio)
    assert tuple(sig) == SIGNAL_NAMES
    v = {k: s.value for k, s in sig.items()}
    assert v["open_greeting"] >= 1 and v["open_child_turns"] == 3 and v["open_rapport"] >= 2
    assert abs(v["lesson_start_min"] - (400 - 5) / 60) < 0.01
    assert v["names_addressed"] == 2 and v["homework"] == 1 and v["close_recap"] == 1 and v["close_goodbye"] >= 1
    assert v["answered_q_rate"] == 1.0             # all 3 teacher questions got a child's reply within 8 s
    assert v["teacher_face_pct"] == 1.0 and v["camera_off_pct"] == 0.0
    assert 0 < v["child_talk_share"] < 0.5 and v["dead_air_pct"] > 0.5
    assert sig["homework"].evidence[0].t == 1720


def test_compute_signals_without_speech_or_frames():
    empty = Transcript("en", 0.0, False, "full", [(0, 600)], [])
    sig = compute_signals(empty, [], np.zeros(16000 * 600, np.float32))
    assert sig["turn_switches_pm"].value is None and sig["teacher_face_pct"].value is None
    assert sig["homework"].value is None and sig["audio_clip_pct"].value == 0.0
```

- [ ] **Step 2: Run, verify fail** → `.venv/Scripts/python -m pytest tests/test_signals.py tests/test_prosody.py -v` FAIL.

- [ ] **Step 3: Implement `rater/prosody.py`**

```python
"""Voice liveliness and audio quality from the raw waveform."""
from __future__ import annotations

import numpy as np

from .types import Segment

SR = 16000
MAX_SEGS = 200
MAX_SEG_S = 4.0


def _robust_spread(x: np.ndarray) -> float:
    p10, p90 = np.percentile(x, [10, 90])
    return float((p90 - p10) / 2.56)


def _teacher_chunks(audio: np.ndarray, segments: list[Segment], min_s: float) -> list[np.ndarray]:
    ts = [s for s in segments if s.role == "teacher" and s.duration >= min_s]
    if len(ts) > MAX_SEGS:
        ts = [ts[int(i * len(ts) / MAX_SEGS)] for i in range(MAX_SEGS)]
    return [audio[int(s.start * SR): int(min(s.end, s.start + MAX_SEG_S) * SR)] for s in ts]


def pitch_var_st(audio: np.ndarray, segments: list[Segment]) -> float | None:
    import librosa
    vals = []
    for ch in _teacher_chunks(audio, segments, 1.0):
        if len(ch) < SR // 2:
            continue
        f0 = librosa.yin(ch, fmin=75, fmax=500, sr=SR, frame_length=1024)
        rms = librosa.feature.rms(y=ch, frame_length=1024, hop_length=256)[0][: len(f0)]
        keep = (rms > 0.5 * np.median(rms)) & (f0 > 76) & (f0 < 499)
        vals.extend(12 * np.log2(f0[keep[: len(f0)]] / 55.0))
    return _robust_spread(np.asarray(vals)) if len(vals) >= 50 else None


def loudness_var_db(audio: np.ndarray, segments: list[Segment]) -> float | None:
    levels = [20 * np.log10(np.sqrt(np.mean(ch ** 2)) + 1e-9) for ch in _teacher_chunks(audio, segments, 0.5) if len(ch)]
    return _robust_spread(np.asarray(levels)) if len(levels) >= 2 else None


def clip_fraction(audio: np.ndarray) -> float:
    return float(np.mean(np.abs(audio) >= 0.98)) if len(audio) else 0.0
```

- [ ] **Step 4: Implement `rater/signals.py`**

```python
"""Turn transcript + frames + audio into the 23 rubric signals, each with evidence."""
from __future__ import annotations

import numpy as np

from . import prosody
from .semantic import SemanticMatcher
from .textsig import hits, lesson_start_min, names_addressed, quote
from .types import Evidence, FrameInfo, Segment, Signal, Transcript, fmt_ts

SIGNAL_NAMES = ("open_greeting", "open_child_turns", "open_rapport", "lesson_start_min",
                "turn_switches_pm", "child_talk_share", "names_addressed", "questions_pm", "answered_q_rate", "child_spread",
                "praise_pm", "pitch_var_st", "loudness_var_db", "teacher_wpm",
                "homework", "close_recap", "close_goodbye",
                "teacher_face_pct", "camera_off_pct", "face_luma", "face_sharpness", "dead_air_pct", "audio_clip_pct")
OPEN_S, RAPPORT_S, RECAP_S, BYE_S = 360.0, 480.0, 600.0, 300.0


def turns(segments: list[Segment], gap_s: float = 1.5) -> list[Segment]:
    out: list[Segment] = []
    for s in sorted((s for s in segments if s.role in ("teacher", "child")), key=lambda s: s.start):
        if out and out[-1].role == s.role and s.start - out[-1].end <= gap_s:
            out[-1] = Segment(out[-1].start, s.end, f"{out[-1].text} {s.text}", s.role)
        else:
            out.append(Segment(s.start, s.end, s.text, s.role))
    return out


def _ev(found, n: int = 3) -> list[Evidence]:
    return [e for _, e in found[:n]]


def compute_signals(tr: Transcript, frames: list[FrameInfo], audio: np.ndarray,
                    semantic: SemanticMatcher | None = None) -> dict[str, Signal]:
    segs = sorted(tr.segments, key=lambda s: s.start)
    cov_min = max(tr.covered_s / 60.0, 1e-9)
    v: dict[str, Signal] = {n: Signal(n, None) for n in SIGNAL_NAMES}
    v["audio_clip_pct"] = Signal("audio_clip_pct", prosody.clip_fraction(audio))
    _presence(v, frames, segs)
    if not segs:
        return v
    t0, t_end = segs[0].start, segs[-1].end
    T = [s for s in segs if s.role == "teacher"]
    tn = turns(segs)
    sem = (lambda kind, a=None, b=None: semantic.match_indices(segs, kind, t_from=a, t_to=b)) if semantic else (lambda *a, **k: set())

    g = hits(segs, "greeting", t_from=t0, t_to=t0 + OPEN_S)
    v["open_greeting"] = Signal("open_greeting", float(len(g)), _ev(g))
    oc = [t for t in tn if t.role == "child" and t0 <= t.start <= t0 + OPEN_S]
    v["open_child_turns"] = Signal("open_child_turns", float(len(oc)), [Evidence(t.start, quote(t.text, 40)) for t in oc[:2]])
    r = hits(segs, "rapport", t_from=t0, t_to=t0 + RAPPORT_S, extra=sem("rapport", t0, t0 + RAPPORT_S))
    v["open_rapport"] = Signal("open_rapport", float(len(r)), _ev(r))
    ls, ls_ev = lesson_start_min(segs, t0)
    v["lesson_start_min"] = Signal("lesson_start_min", ls, ls_ev)

    labelled = tn
    if any(t.role == "child" for t in labelled) and T:
        switches = sum(1 for a, b in zip(labelled, labelled[1:]) if a.role != b.role)
        v["turn_switches_pm"] = Signal("turn_switches_pm", switches / cov_min)
        td = sum(s.duration for s in segs if s.role == "teacher"); cd = sum(s.duration for s in segs if s.role == "child")
        v["child_talk_share"] = Signal("child_talk_share", cd / max(td + cd, 1e-9))
        qs = [k for k, t in enumerate(labelled) if t.role == "teacher" and "?" in t.text]
        if len(qs) >= 3:
            ans = [k for k in qs if k + 1 < len(labelled) and labelled[k + 1].role == "child"
                   and labelled[k + 1].start - labelled[k].end <= 8.0]
            v["answered_q_rate"] = Signal("answered_q_rate", len(ans) / len(qs),
                                          [Evidence(labelled[k].start, f"{quote(labelled[k].text, 40)} → {quote(labelled[k + 1].text, 25)}") for k in ans[:2]])
        blocks = {int(s.start // 300) for s in segs}
        child_blocks = {int(t.start // 300) for t in labelled if t.role == "child"}
        v["child_spread"] = Signal("child_spread", len(child_blocks & blocks) / max(len(blocks), 1))
    if T:
        n, ev = names_addressed(segs)
        v["names_addressed"] = Signal("names_addressed", float(n), ev[:4])
        q = [s for s in T if "?" in s.text]
        v["questions_pm"] = Signal("questions_pm", len(q) / cov_min, [Evidence(s.start, quote(s.text)) for s in q[:2]])
        p = hits(segs, "praise")
        v["praise_pm"] = Signal("praise_pm", len(p) / cov_min, _ev(p, 2))
        words = sum(len(s.text.split()) for s in T); tdur = sum(s.duration for s in T) / 60.0
        v["teacher_wpm"] = Signal("teacher_wpm", words / tdur if tdur > 0.5 else None)
        v["pitch_var_st"] = Signal("pitch_var_st", prosody.pitch_var_st(audio, segs))
        v["loudness_var_db"] = Signal("loudness_var_db", prosody.loudness_var_db(audio, segs))
        hw = hits(segs, "homework", extra=sem("homework"))
        v["homework"] = Signal("homework", float(len(hw)), _ev(hw))
        rc = hits(segs, "recap", t_from=t_end - RECAP_S)
        v["close_recap"] = Signal("close_recap", float(len(rc)), _ev(rc, 2))
        gb = hits(segs, "goodbye", t_from=t_end - BYE_S)
        v["close_goodbye"] = Signal("close_goodbye", float(len(gb)), _ev(gb, 2))

    gaps, dead = [], 0.0
    for a, b in tr.covered:
        inside = [s for s in segs if a <= s.start <= b]
        edges = [a] + [x for s in inside for x in (s.start, s.end)] + [b]
        for k in range(0, len(edges) - 1, 2):
            gap = edges[k + 1] - edges[k]
            if gap > 20.0:
                dead += gap; gaps.append((edges[k], gap))
    gaps.sort(key=lambda g: -g[1])
    v["dead_air_pct"] = Signal("dead_air_pct", dead / max(tr.covered_s, 1e-9),
                               [Evidence(t, f"{g:.0f} s of silence from {fmt_ts(t)}") for t, g in gaps[:2]])
    return v


def _presence(v: dict[str, Signal], frames: list[FrameInfo], segs: list[Segment]) -> None:
    if not frames:
        return
    tspans = [(s.start - 1.0, s.end + 1.0) for s in segs if s.role == "teacher"]
    during = [f for f in frames if any(a <= f.t <= b for a, b in tspans)] if tspans else []
    pool = during if len(during) >= 10 else frames
    v["teacher_face_pct"] = Signal("teacher_face_pct", sum(f.face_full or f.face_thumb for f in pool) / len(pool))
    off = [f for f in frames if f.kind == "camera_off"]
    runs, start, prev = [], None, None
    for f in frames:
        if f.kind == "camera_off":
            start = f.t if start is None else start
            prev = f.t
        elif start is not None:
            runs.append((start, prev)); start = None
    if start is not None:
        runs.append((start, prev))
    runs.sort(key=lambda r: r[0] - r[1])
    v["camera_off_pct"] = Signal("camera_off_pct", len(off) / len(frames),
                                 [Evidence(a, f"camera-off tile {fmt_ts(a)}–{fmt_ts(b)}") for a, b in runs[:2]])
    lum = [f.face_luma for f in frames if f.face_luma is not None]
    shp = [f.face_sharpness for f in frames if f.face_sharpness is not None]
    v["face_luma"] = Signal("face_luma", float(np.median(lum)) if len(lum) >= 3 else None)
    v["face_sharpness"] = Signal("face_sharpness", float(np.median(shp)) if len(shp) >= 3 else None)
```

- [ ] **Step 5: Run tests, verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_signals.py tests/test_prosody.py -v` → 6 passed. Fix the dead-air loop if `test_compute_signals_full_class` fails on `dead_air_pct`: gaps are between consecutive segment edges inside each covered range.

- [ ] **Step 6: Commit**

```bash
git add rater/prosody.py rater/signals.py tests/test_signals.py tests/test_prosody.py
git commit -m "feat: the 23 rubric signals with evidence"
```

---

### Task 10: Rubric — calibration, scoring, confidence, leave-one-out

**Files:**
- Create: `rater/rubric.py`
- Test: `tests/test_rubric.py`

**Interfaces:**
- Consumes: `RATINGS`, `Rating` (Task 2), `SIGNAL_NAMES` (Task 9)
- Produces: `CRITERIA: dict[str, tuple[str, float, list[str]]]`, `DIRECTION: dict[str, int]`, `isotonic(xs) -> list[float]`, `signal_score(v_oriented, anchors) -> float`, `calibrate(samples) -> dict`, `overall(values, calib) -> tuple[float, dict[str, float|None], dict[str, float|None]]`, `rate(score, cuts) -> Rating`, `confidence(score, cuts, flags) -> str`, `leave_one_out(samples) -> list[dict]`, `load_calibration(path=None) -> dict`, `@dataclass Assessment(rating, score, confidence, criteria, signal_scores, flags)`, `assess(values, calib, flags) -> Assessment`
- Sample format: `samples = {"excellent-1": {"label": "Excellent", "values": {signal_name: float|None}}}`

- [ ] **Step 1: Write failing tests**

```python
import math

from rater.rubric import (CRITERIA, assess, calibrate, confidence, isotonic, leave_one_out, overall, rate,
                          signal_score)
from rater.signals import SIGNAL_NAMES


def test_criteria_cover_every_signal_once_and_weights_sum_to_one():
    names = [n for _, _, sigs in CRITERIA.values() for n in sigs]
    assert sorted(names) == sorted(SIGNAL_NAMES)
    assert abs(sum(w for _, w, _ in CRITERIA.values()) - 1.0) < 1e-9


def test_isotonic_pools_violations():
    assert isotonic([1, 3, 2, 4]) == [1, 2.5, 2.5, 4]


def test_signal_score_curve():
    a = [1.0, 2.0, 3.0, 4.0]
    assert signal_score(1.0, a) == 0.5 and signal_score(4.0, a) == 3.5
    assert signal_score(2.5, a) == 2.0
    assert signal_score(-100, a) == 0.0 and signal_score(100, a) == 4.0


def make_samples():
    """Signal 'praise_pm' tracks the label; 'teacher_wpm' is noise; 'camera_off_pct' is lower-is-better."""
    rows = {"Poor": [(0.1, 150, 0.30), (0.2, 170, 0.25), (0.15, 160, 0.4), (0.12, 140, 0.35)],
            "Average": [(0.3, 135, 0.2), (0.35, 175, 0.15)], "Good": [(0.6, 165, 0.1), (0.7, 145, 0.08)],
            "Excellent": [(1.0, 155, 0.02), (1.2, 172, 0.0)]}
    out = {}
    for label, rs in rows.items():
        for k, (p, w, c) in enumerate(rs, 1):
            vals = {n: None for n in SIGNAL_NAMES}
            vals.update(praise_pm=p, teacher_wpm=w, camera_off_pct=c)
            out[f"{label.lower()}-{k}"] = {"label": label, "values": vals}
    return out


def test_calibrate_selects_informative_signals_only():
    cal = calibrate(make_samples())
    assert cal["signals"]["praise_pm"]["scored"] and cal["signals"]["camera_off_pct"]["scored"]
    assert not cal["signals"]["teacher_wpm"]["scored"]
    assert not cal["signals"]["homework"]["scored"]            # no data at all
    assert cal["cuts"] == sorted(cal["cuts"])


def test_overall_renormalises_missing_criteria():
    cal = calibrate(make_samples())
    vals = {n: None for n in SIGNAL_NAMES}; vals["praise_pm"] = 1.1
    total, crit, _ = overall(vals, cal)
    assert crit["warmth"] is not None and crit["opening"] is None and math.isclose(total, crit["warmth"])
    assert math.isnan(overall({n: None for n in SIGNAL_NAMES}, cal)[0])


def test_rate_and_confidence():
    cuts = [1.5, 2.25, 3.0]
    assert [rate(s, cuts) for s in (0.4, 1.8, 2.6, 3.5)] == ["Poor", "Average", "Good", "Excellent"]
    assert confidence(3.6, cuts, []) == "high"
    assert confidence(3.1, cuts, []) == "low"
    assert confidence(2.6, cuts, ["non-English"]) == "medium"
    assert confidence(float("nan"), cuts, []) == "low"


def test_leave_one_out_and_assess():
    s = make_samples()
    rows = leave_one_out(s)
    assert len(rows) == len(s) and {r["id"] for r in rows} == set(s)
    acc = sum(r["pred"] == r["label"] for r in rows) / len(rows)
    assert acc >= 0.5
    a = assess(s["excellent-1"]["values"], calibrate(s), [])
    assert a.rating == "Excellent" and a.criteria["warmth"] is not None
```

- [ ] **Step 2: Run, verify fail** → `.venv/Scripts/python -m pytest tests/test_rubric.py -v` FAIL.

- [ ] **Step 3: Implement `rater/rubric.py`**

```python
"""Evidence rubric: calibrate on labelled samples, score signals 0-4, weight criteria, band the total."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .types import RATINGS, Rating

CRITERIA: dict[str, tuple[str, float, list[str]]] = {
    "opening": ("Opening & rapport", 0.25, ["open_greeting", "open_child_turns", "open_rapport", "lesson_start_min"]),
    "interaction": ("Individual attention & interaction", 0.25,
                    ["turn_switches_pm", "child_talk_share", "names_addressed", "questions_pm", "answered_q_rate", "child_spread"]),
    "warmth": ("Warmth & energy", 0.20, ["praise_pm", "pitch_var_st", "loudness_var_db", "teacher_wpm"]),
    "closing": ("Closing & homework", 0.15, ["homework", "close_recap", "close_goodbye"]),
    "presence": ("Presence & AV quality", 0.15,
                 ["teacher_face_pct", "camera_off_pct", "face_luma", "face_sharpness", "dead_air_pct", "audio_clip_pct"]),
}
DIRECTION = {n: 1 for _, _, sigs in CRITERIA.values() for n in sigs}
DIRECTION.update(camera_off_pct=-1, dead_air_pct=-1, audio_clip_pct=-1)
MIN_RHO, MIN_SAMPLES = 0.3, 6
DEFAULT_CUTS = [1.5, 2.25, 3.0]
CALIBRATION_PATH = Path(__file__).with_name("calibration.json")


def isotonic(xs: list[float]) -> list[float]:
    blocks = [[float(x), 1] for x in xs]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            (a, na), (b, nb) = blocks[i], blocks[i + 1]
            blocks[i:i + 2] = [[(a * na + b * nb) / (na + nb), na + nb]]
            i = max(i - 1, 0)
        else:
            i += 1
    return [v for v, n in blocks for _ in range(n)]


def signal_score(v: float, anchors: list[float]) -> float:
    a = [float(x) for x in anchors]
    for i in range(1, 4):
        a[i] = max(a[i], a[i - 1] + 1e-9)
    step = (a[3] - a[0]) / 6.0
    return float(np.interp(v, [a[0] - step, *a, a[3] + step], [0.0, 0.5, 1.5, 2.5, 3.5, 4.0]))


def _spearman(x: list[float], y: list[float]) -> float:
    from scipy.stats import spearmanr
    r = spearmanr(x, y).statistic
    return 0.0 if r is None or not math.isfinite(r) else float(r)


def _finite(v) -> bool:
    return v is not None and math.isfinite(float(v))


def calibrate(samples: dict) -> dict:
    rank = {r: i for i, r in enumerate(RATINGS)}
    sigs = {}
    for name, d in DIRECTION.items():
        pts = [(rank[s["label"]], float(s["values"][name])) for s in samples.values() if _finite(s["values"].get(name))]
        groups = {r: [v for k, v in pts if k == rank[r]] for r in RATINGS}
        typical = {r: (float(np.median(g)) if g else None) for r, g in groups.items()}
        e = {"direction": d, "n": len(pts), "rho": 0.0, "scored": False, "anchors": None, "typical": typical}
        if len(pts) >= MIN_SAMPLES and all(groups.values()):
            rho = _spearman([k for k, _ in pts], [v for _, v in pts])
            anchors = isotonic([d * typical[r] for r in RATINGS])
            e.update(rho=rho, anchors=anchors, scored=bool(rho * d >= MIN_RHO and anchors[-1] - anchors[0] > 1e-9))
        sigs[name] = e
    cal = {"version": 1, "signals": sigs, "cuts": list(DEFAULT_CUTS),
           "criteria": {k: {"label": lab, "weight": w, "signals": s} for k, (lab, w, s) in CRITERIA.items()}}
    by = {r: [] for r in RATINGS}
    for s in samples.values():
        sc = overall(s["values"], cal)[0]
        if math.isfinite(sc):
            by[s["label"]].append(sc)
    if all(by.values()):
        means = isotonic([float(np.mean(by[r])) for r in RATINGS])
        cal["cuts"] = [(means[i] + means[i + 1]) / 2 for i in range(3)]
        cal["group_means"] = dict(zip(RATINGS, means))
    return cal


def overall(values: dict, cal: dict) -> tuple[float, dict, dict]:
    sig = {}
    for name, e in cal["signals"].items():
        v = values.get(name)
        sig[name] = signal_score(e["direction"] * float(v), e["anchors"]) if e["scored"] and _finite(v) else None
    crit = {}
    for key, c in cal["criteria"].items():
        xs = [sig[n] for n in c["signals"] if sig.get(n) is not None]
        crit[key] = float(np.mean(xs)) if xs else None
    w = {k: c["weight"] for k, c in cal["criteria"].items() if crit[k] is not None}
    if not w:
        return float("nan"), crit, sig
    return sum(w[k] * crit[k] for k in w) / sum(w.values()), crit, sig


def rate(score: float, cuts: list[float]) -> Rating:
    if not math.isfinite(score):
        return "Poor"
    return RATINGS[sum(score >= c for c in cuts)]


def confidence(score: float, cuts: list[float], flags: list[str]) -> str:
    if not math.isfinite(score):
        return "low"
    margin = min(abs(score - c) for c in cuts)
    if margin < 0.15 or len(flags) >= 2:
        return "low"
    if margin >= 0.35 and not flags:
        return "high"
    return "medium"


def leave_one_out(samples: dict) -> list[dict]:
    rows = []
    for sid in sorted(samples):
        cal = calibrate({k: v for k, v in samples.items() if k != sid})
        sc = overall(samples[sid]["values"], cal)[0]
        rows.append({"id": sid, "label": samples[sid]["label"], "score": sc, "pred": rate(sc, cal["cuts"])})
    return rows


def load_calibration(path: Path | None = None) -> dict:
    return json.loads(Path(path or CALIBRATION_PATH).read_text(encoding="utf-8"))


@dataclass
class Assessment:
    rating: Rating
    score: float
    confidence: str
    criteria: dict
    signal_scores: dict
    flags: list[str] = field(default_factory=list)


def assess(values: dict, cal: dict, flags: list[str]) -> Assessment:
    total, crit, sig = overall(values, cal)
    return Assessment(rate(total, cal["cuts"]), total, confidence(total, cal["cuts"], flags), crit, sig, list(flags))
```

- [ ] **Step 4: Run, verify pass** → 7 passed.

- [ ] **Step 5: Commit**

```bash
git add rater/rubric.py tests/test_rubric.py
git commit -m "feat: calibrated evidence rubric with leave-one-out validation"
```

---

### Task 11: Report — HTML, timeline, tips, JSON

**Files:**
- Create: `rater/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `Assessment`, `CRITERIA` (Task 10); `Signal`, `Segment`, `FrameInfo`, `fmt_ts` (Task 2)
- Produces: `bullets(criterion_key, signals, assessment, cal) -> list[str]` (plain text with a leading ✅ / ⚠️ / •), `tips(assessment, signals, n=3) -> list[str]`, `headline(assessment) -> str`, `timeline_svg(segments, frames, duration_s, markers) -> str`, `render_html(assessment, signals, cal, segments, frames, duration_s, notes) -> str`, `to_json(assessment, signals, notes) -> dict`

- [ ] **Step 1: Write failing tests**

```python
from rater.report import bullets, headline, render_html, timeline_svg, tips, to_json
from rater.rubric import Assessment
from rater.signals import SIGNAL_NAMES
from rater.types import Evidence, FrameInfo, Segment, Signal


def cal():
    sig = {n: {"direction": -1 if n in ("camera_off_pct", "dead_air_pct", "audio_clip_pct") else 1, "scored": True,
               "anchors": [0, 1, 2, 3], "typical": {"Poor": 0, "Average": 1, "Good": 2, "Excellent": 3}} for n in SIGNAL_NAMES}
    return {"signals": sig, "cuts": [1.5, 2.25, 3.0]}


def signals(homework=0.0):
    s = {n: Signal(n, 1.0) for n in SIGNAL_NAMES}
    s["homework"] = Signal("homework", homework, [Evidence(1720, "“For homework solve the puzzles”")] if homework else [])
    s["open_greeting"] = Signal("open_greeting", 3.0, [Evidence(41, "“Hello everyone!”")])
    return s


def assessment(**kw):
    crit = {"opening": 3.2, "interaction": 2.0, "warmth": 2.4, "closing": 0.9, "presence": None}
    sc = {n: 2.0 for n in SIGNAL_NAMES} | {"homework": 0.5, "open_greeting": 3.5}
    base = dict(rating="Good", score=2.6, confidence="medium", criteria=crit, signal_scores=sc, flags=[])
    base.update(kw)
    return Assessment(**base)


def test_bullets_carry_evidence_and_markers():
    b = bullets("opening", signals(), assessment(), cal())
    assert b[0].startswith("✅") and "00:41" in b[0] and "Hello everyone" in b[0]
    hw = bullets("closing", signals(), assessment(), cal())
    assert any(x.startswith("⚠️") and "No homework" in x for x in hw)


def test_report_says_not_enough_evidence():
    b = bullets("presence", {n: Signal(n, None) for n in SIGNAL_NAMES}, assessment(), cal())
    assert b == ["• Not enough evidence in this recording to judge this."]


def test_tips_target_weakest_signals():
    t = tips(assessment(), signals())
    assert len(t) == 3 and "homework" in t[0].lower()


def test_headline_names_strength_and_gap():
    h = headline(assessment())
    assert "Opening & rapport" in h and "Closing & homework" in h


def test_timeline_svg_and_html_and_json():
    segs = [Segment(0, 30, "a", "teacher"), Segment(30, 40, "b", "child")]
    frames = [FrameInfo(12, "camera_off", False, False)]
    svg = timeline_svg(segs, frames, 120, {"homework": 90})
    assert svg.startswith("<svg") and "homework" in svg
    html = render_html(assessment(), signals(1.0), cal(), segs, frames, 120, ["Transcribed 2 of 2 minutes."])
    assert "Good" in html and "Transcribed 2 of 2 minutes." in html and "<script" not in html
    j = to_json(assessment(), signals(), ["n"])
    assert j["rating"] == "Good" and j["signals"]["homework"]["value"] == 0.0
```

- [ ] **Step 2: Run, verify fail** → `.venv/Scripts/python -m pytest tests/test_report.py -v` FAIL.

- [ ] **Step 3: Implement `rater/report.py`**

```python
"""Turn an Assessment into readable, evidence-backed output (HTML for the app, JSON for download)."""
from __future__ import annotations

import html
import math
from dataclasses import asdict

from .rubric import CRITERIA, Assessment
from .types import FrameInfo, Segment, Signal, fmt_ts

PCT = {"child_talk_share", "answered_q_rate", "child_spread", "teacher_face_pct", "camera_off_pct", "dead_air_pct", "audio_clip_pct"}
DESCRIBE = {
    "open_greeting": "{v:.0f} greeting(s) in the first 6 minutes",
    "open_child_turns": "{v:.0f} child turn(s) in the first 6 minutes",
    "open_rapport": "{v:.0f} rapport or introduction moment(s) before the lesson",
    "lesson_start_min": "chess content started {v:.1f} min into the class",
    "turn_switches_pm": "{v:.1f} teacher↔child turn switches per minute",
    "child_talk_share": "children spoke {p} of the talk time",
    "names_addressed": "{v:.0f} different children called by name",
    "questions_pm": "{v:.1f} questions per minute from the teacher",
    "answered_q_rate": "{p} of the teacher's questions got a child's answer within 8 s",
    "child_spread": "children spoke in {p} of 5-minute stretches",
    "praise_pm": "{v:.2f} specific praise phrases per minute",
    "pitch_var_st": "voice pitch varied by {v:.1f} semitones (liveliness)",
    "loudness_var_db": "voice loudness varied by {v:.1f} dB",
    "teacher_wpm": "teacher spoke at {v:.0f} words per minute",
    "homework": "{v:.0f} homework mention(s)",
    "close_recap": "{v:.0f} recap phrase(s) in the last 10 minutes",
    "close_goodbye": "{v:.0f} goodbye phrase(s) in the last 5 minutes",
    "teacher_face_pct": "teacher's face visible in {p} of frames while teaching",
    "camera_off_pct": "a camera-off tile showed in {p} of frames",
    "face_luma": "face brightness {v:.0f}/255",
    "face_sharpness": "face sharpness score {v:.0f}",
    "dead_air_pct": "{p} of the class was silences longer than 20 s",
    "audio_clip_pct": "{p} of the audio was clipped",
}
ZERO = {"homework": "No homework set anywhere in the class",
        "open_greeting": "No greeting heard in the first 6 minutes",
        "open_rapport": "No rapport-building or introductions before the lesson",
        "close_goodbye": "No proper goodbye in the last 5 minutes",
        "close_recap": "No recap of the lesson at the end",
        "names_addressed": "Children were not called on by name"}
TIPS = {
    "open_greeting": "Open with a warm greeting for each child as they join.",
    "open_child_turns": "Get every child talking in the first few minutes before starting the lesson.",
    "open_rapport": "Spend the first minutes on rapport: ask about their day and give new joiners time to introduce themselves.",
    "lesson_start_min": "Don't jump straight into revision: build rapport first.",
    "turn_switches_pm": "Make it a conversation: ask, wait for an answer, respond, and move to the next child.",
    "child_talk_share": "Let the children talk more: have them explain their moves aloud.",
    "names_addressed": "Call on children individually by name so everyone is included.",
    "questions_pm": "Ask more questions during the lesson instead of explaining continuously.",
    "answered_q_rate": "After a question, pause and invite a specific child to answer.",
    "child_spread": "Keep the children involved throughout, not only at the start.",
    "praise_pm": "Praise specific good moves (\"Well done, that fork wins the queen!\").",
    "pitch_var_st": "Use a more energetic, pleasant tone: vary your voice to keep children engaged.",
    "loudness_var_db": "Add energy and emphasis to your voice on key moments.",
    "teacher_wpm": "Keep a lively pace in your explanations.",
    "homework": "Give homework at the end (for example puzzles to solve before the next class).",
    "close_recap": "End with a short recap of what was learned today.",
    "close_goodbye": "Close properly: recap, homework, and a warm goodbye to each child.",
    "teacher_face_pct": "Keep your camera on and your face visible while teaching.",
    "camera_off_pct": "Avoid turning the camera off during the class.",
    "face_luma": "Sit somewhere with more light on your face.",
    "face_sharpness": "Improve video clarity (lighting, camera focus, or a simpler virtual background).",
    "dead_air_pct": "Avoid long silences: talk through what the children are doing.",
    "audio_clip_pct": "Lower the microphone gain: the audio is distorting.",
}


def _fmt(name: str, v: float) -> str:
    p = f"{v * 100:.0f}%" if name != "audio_clip_pct" else f"{v * 100:.2f}%"
    return DESCRIBE[name].format(v=v, p=p)


def _line(name: str, sig: Signal, score: float | None) -> str:
    mark = "✅" if score is not None and score >= 2.5 else ("⚠️" if score is not None and score <= 1.5 else "•")
    text = ZERO[name] if sig.value == 0 and name in ZERO else _fmt(name, float(sig.value))
    ev = "; ".join(f"{fmt_ts(e.t)} {e.text}".strip() for e in sig.evidence[:2])
    return f"{mark} {text[0].upper() + text[1:]}" + (f" — {ev}" if ev else "")


def bullets(key: str, signals: dict[str, Signal], a: Assessment, cal: dict) -> list[str]:
    names = [n for n in CRITERIA[key][2] if signals.get(n) and signals[n].value is not None]
    scored = sorted((n for n in names if a.signal_scores.get(n) is not None), key=lambda n: -a.signal_scores[n])
    if not scored:
        return ["• Not enough evidence in this recording to judge this."]
    pick = scored[:2] + [n for n in scored[2:][-2:] if n not in scored[:2]]
    return [_line(n, signals[n], a.signal_scores[n]) for n in pick[:4]]


def tips(a: Assessment, signals: dict[str, Signal], n: int = 3) -> list[str]:
    ranked = sorted((s for s in a.signal_scores if a.signal_scores[s] is not None and s in TIPS), key=lambda s: a.signal_scores[s])
    return [TIPS[s] for s in ranked[:n] if a.signal_scores[s] < 2.5] or ["Keep doing what works: no clear weak spot stood out."]


def headline(a: Assessment) -> str:
    present = {k: v for k, v in a.criteria.items() if v is not None}
    if not present:
        return "Not enough evidence to compare criteria."
    best, worst = max(present, key=present.get), min(present, key=present.get)
    return (f"Strongest: {CRITERIA[best][0]} ({present[best]:.1f}/4). "
            f"Biggest gap: {CRITERIA[worst][0]} ({present[worst]:.1f}/4).")


def timeline_svg(segments: list[Segment], frames: list[FrameInfo], duration_s: float, markers: dict[str, float]) -> str:
    mins = max(1, math.ceil(duration_s / 60)); W, H, bw = 720, 120, 720 / max(1, math.ceil(duration_s / 60))
    t = [0.0] * mins; c = [0.0] * mins; m = [0.0] * mins
    for s in segments:
        k = min(mins - 1, int(s.start // 60)); bucket = {"teacher": t, "child": c, "media": m}.get(s.role)
        if bucket is not None:
            bucket[k] += s.duration
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Talk timeline" style="width:100%;max-width:{W}px">']
    for k in range(mins):
        y = 80
        for val, col in ((t[k], "#3b82f6"), (c[k], "#f59e0b"), (m[k], "#9ca3af")):
            h = 70 * min(val, 60) / 60
            if h:
                parts.append(f'<rect x="{k * bw:.1f}" y="{y - h:.1f}" width="{max(bw - 1, 1):.1f}" height="{h:.1f}" fill="{col}"/>')
                y -= h
    for f in frames:
        if f.kind == "camera_off":
            parts.append(f'<rect x="{f.t / 60 * bw:.1f}" y="86" width="{max(bw * 0.1, 1):.1f}" height="8" fill="#ef4444"/>')
    for label, ts in markers.items():
        x = ts / 60 * bw
        parts.append(f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="96" stroke="#10b981" stroke-dasharray="3 2"/>'
                     f'<text x="{x + 2:.1f}" y="10" font-size="10" fill="#10b981">{html.escape(label)}</text>')
    for k in range(0, mins, 10):
        parts.append(f'<text x="{k * bw:.1f}" y="112" font-size="10" fill="#6b7280">{k} min</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_html(a: Assessment, signals: dict[str, Signal], cal: dict, segments: list[Segment],
                frames: list[FrameInfo], duration_s: float, notes: list[str]) -> str:
    e = html.escape
    color = {"Excellent": "#059669", "Good": "#2563eb", "Average": "#d97706", "Poor": "#dc2626"}[a.rating]
    score = f"{a.score:.1f}/4" if math.isfinite(a.score) else "n/a"
    out = [f'<div style="font-family:system-ui,sans-serif;line-height:1.45">',
           f'<div style="border-left:6px solid {color};padding:8px 14px;margin-bottom:12px">'
           f'<div style="font-size:28px;font-weight:700;color:{color}">{e(a.rating)}</div>'
           f'<div>Score {score} · {e(a.confidence)} confidence</div><div>{e(headline(a))}</div></div>']
    for key, (label, weight, _) in CRITERIA.items():
        s = a.criteria.get(key)
        bar = f'<span style="display:inline-block;width:{(s or 0) * 25:.0f}px;height:8px;background:{color}"></span>' if s is not None else ""
        out.append(f'<h3 style="margin:14px 0 4px">{e(label)} <small>({weight:.0%})</small> '
                   f'<span style="font-weight:400">{"" if s is None else f"{s:.1f}/4"}</span> {bar}</h3><ul>')
        out += [f"<li>{e(b)}</li>" for b in bullets(key, signals, a, cal)]
        out.append("</ul>")
    out.append("<h3>What would raise this rating</h3><ol>" + "".join(f"<li>{e(t)}</li>" for t in tips(a, signals)) + "</ol>")
    markers = {}
    for name, label in (("open_greeting", "greeting"), ("homework", "homework"), ("close_goodbye", "goodbye")):
        ev = signals.get(name).evidence if signals.get(name) else []
        if ev and ev[0].t is not None:
            markers[label] = ev[0].t
    out.append("<h3>Timeline</h3><p><small>Blue: teacher speaking · amber: children · grey: played media · red: camera-off · green: key moments</small></p>")
    out.append(timeline_svg(segments, frames, duration_s, markers))
    out.append('<details><summary>All measured signals vs typical values in the samples</summary><table>'
               "<tr><th>Signal</th><th>This class</th><th>Poor</th><th>Average</th><th>Good</th><th>Excellent</th><th>Used</th></tr>")
    for n, sig in signals.items():
        c = cal["signals"].get(n, {}); typ = c.get("typical", {})
        cell = lambda v: "–" if v is None else f"{v:.2f}"
        out.append(f"<tr><td>{e(n)}</td><td>{cell(sig.value)}</td>" + "".join(f"<td>{cell(typ.get(r))}</td>" for r in ("Poor", "Average", "Good", "Excellent"))
                   + f"<td>{'yes' if c.get('scored') else 'shown only'}</td></tr>")
    out.append("</table></details>")
    if notes:
        out.append("<h3>Reliability notes</h3><ul>" + "".join(f"<li>{e(x)}</li>" for x in notes) + "</ul>")
    out.append("</div>")
    return "".join(out)


def to_json(a: Assessment, signals: dict[str, Signal], notes: list[str]) -> dict:
    d = asdict(a)
    d["score"] = a.score if math.isfinite(a.score) else None
    d["signals"] = {n: {"value": s.value, "evidence": [asdict(x) for x in s.evidence]} for n, s in signals.items()}
    d["notes"] = notes
    return d
```

- [ ] **Step 4: Run, verify pass** → 5 passed.

- [ ] **Step 5: Commit**

```bash
git add rater/report.py tests/test_report.py
git commit -m "feat: evidence-backed HTML report, timeline, tips and JSON"
```

---

### Task 12: Pipeline, sample extraction, speaker validation, calibration

**Files:**
- Create: `rater/pipeline.py`, `scripts/extract_samples.py`, `scripts/validate_speakers.py`, `scripts/calibrate.py`
- Create (generated, committed): `rater/calibration.json`, `docs/validation.md`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: everything above
- Produces: `Config` (fields below), `class Models(cfg)` with lazy `.transcriber`, `.embedder`, `.faces`, `.semantic` and `.warm_up()`; `@dataclass Analysis(probe, transcript, frames, signals, flags, timings)`; `analyse(video, workdir, models, cfg, progress) -> Analysis`; `reliability_flags(probe, transcript, frames, n_embedded) -> list[str]`; `run_job(video, models, cfg, cal, progress) -> tuple[str, dict]` (HTML, JSON dict); `samples_from_data(data_dir) -> dict` (calibration input built from `data/*.json`)

```python
@dataclass
class Config:
    whisper_model: str = "small"          # set from docs/benchmark.md
    cpu_threads: int = 2
    asr_budget_s: float = 3600.0          # set from docs/benchmark.md
    frame_every_s: float = 6.0
    max_frames: int = 900
    speaker_model: str = "wespeaker_en_voxceleb_resnet34_LM.onnx"
    teacher_sim: float = 0.5              # tuned by validate_speakers.py
    cluster_threshold: float = 0.6        # tuned by validate_speakers.py
    semantic_threshold: float = 0.78
```

- [ ] **Step 1: Write failing tests** (models faked so the test is fast and offline)

```python
from pathlib import Path

import numpy as np

from rater.pipeline import Analysis, Config, analyse, reliability_flags
from rater.types import FrameInfo, ProbeInfo, Segment, Transcript


class FakeTranscriber:
    def __init__(self, lang="en"): self.lang = lang
    def transcribe(self, audio, budget_s, on_progress=None):
        segs = [Segment(1, 4, "Hello everyone, how are you?"), Segment(5, 6, "Fine ma'am"), Segment(7, 10, "The knight moves, check the board, pawn!")]
        return Transcript(self.lang, 0.95, self.lang != "en", "full", [(0, len(audio) / 16000)], segs)


class FakeEmbedder:
    def embed(self, samples): return np.ones(8, np.float32)


class FakeFaces:
    def detect(self, bgr): return []


class FakeModels:
    def __init__(self, lang="en"):
        self.transcriber, self.embedder, self.faces, self.semantic = FakeTranscriber(lang), FakeEmbedder(), FakeFaces(), None


def test_analyse_runs_end_to_end(synth_video, tmp_path):
    a = analyse(synth_video, tmp_path, FakeModels(), Config(), lambda f, m: None)
    assert isinstance(a, Analysis) and a.probe.has_audio and len(a.frames) >= 3
    assert set(a.signals) and a.timings["asr"] >= 0


def test_analyse_without_audio(silent_video, tmp_path):
    a = analyse(silent_video, tmp_path, FakeModels(), Config(), lambda f, m: None)
    assert a.transcript.segments == [] and any("no audio" in f.lower() for f in a.flags)
    assert a.signals["teacher_face_pct"].value is not None or a.frames == []


def test_flags_non_english():
    p = ProbeInfo(3600, 1920, 1080, 25, True)
    t = Transcript("ml", 0.9, True, "windows", [(0, 600), (3000, 3600)], [Segment(0, 1, "x")])
    flags = reliability_flags(p, t, [FrameInfo(0, "share", False, False)] * 30, n_embedded=50)
    assert any("translated" in f for f in flags) and any("Transcribed 20 of 60 minutes" in f for f in flags)
```

- [ ] **Step 2: Run, verify fail** → `.venv/Scripts/python -m pytest tests/test_pipeline.py -v` FAIL.

- [ ] **Step 3: Implement `rater/pipeline.py`**

```python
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
    whisper_model: str = "small"
    cpu_threads: int = 2
    asr_budget_s: float = 3600.0
    frame_every_s: float = 6.0
    max_frames: int = 900
    speaker_model: str = "wespeaker_en_voxceleb_resnet34_LM.onnx"
    teacher_sim: float = 0.5
    cluster_threshold: float = 0.6
    semantic_threshold: float = 0.78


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
    if tr.mode == "windows":
        f.append(f"Transcribed {tr.covered_s / 60:.0f} of {probe.duration_s / 60:.0f} minutes (opening, closing and samples in between) to stay within the time limit.")
    if len(frames) < 20:
        f.append(f"Only {len(frames)} video frames could be checked.")
    if probe.has_audio and tr.segments and n_embedded < 3:
        f.append("Could not tell the teacher's voice from the children's: interaction signals are missing.")
    if 0 < probe.duration_s < 600:
        f.append("The recording is under 10 minutes long.")
    return f


def analyse(video: Path, workdir: Path, models, cfg: Config, progress: Progress) -> Analysis:
    tm: dict[str, float] = {}
    t = time.time(); progress(0.02, "Reading the video"); probe = media.probe(video); tm["probe"] = time.time() - t
    audio = np.zeros(0, np.float32)
    if probe.has_audio:
        t = time.time(); progress(0.05, "Extracting audio")
        audio = media.load_wav(media.extract_audio(video, workdir / "audio.wav")); tm["audio"] = time.time() - t
    t = time.time(); progress(0.10, "Sampling video frames")
    refs = media.extract_frames(video, workdir / "frames", cfg.frame_every_s, 960, cfg.max_frames); tm["frames"] = time.time() - t
    t = time.time()
    if len(audio) > media.SR:
        tr = models.transcriber.transcribe(audio, cfg.asr_budget_s, lambda x: progress(0.12 + 0.58 * x, "Transcribing speech"))
    else:
        tr = Transcript("en", 0.0, False, "full", [(0.0, probe.duration_s)], [])
    tm["asr"] = time.time() - t
    t = time.time(); progress(0.72, "Telling the teacher's voice from the children's")
    emb = embed_segments(audio, tr.segments, models.embedder) if tr.segments else {}
    assign_roles(tr.segments, emb, cfg.teacher_sim, cfg.cluster_threshold); tm["speakers"] = time.time() - t
    t = time.time(); progress(0.80, "Checking the teacher on camera")
    frames = run_vision(refs, models.faces, lambda x: progress(0.80 + 0.12 * x, "Checking the teacher on camera")); tm["vision"] = time.time() - t
    t = time.time(); progress(0.93, "Measuring the class")
    sig = compute_signals(tr, frames, audio, models.semantic); tm["signals"] = time.time() - t
    return Analysis(probe, tr, frames, sig, reliability_flags(probe, tr, frames, len(emb)), tm)


def run_job(video: Path, models, cfg: Config, cal: dict, progress: Progress) -> tuple[str, dict]:
    workdir = Path(tempfile.mkdtemp(prefix="classrater_"))
    try:
        a = analyse(video, workdir, models, cfg, progress)
        values = {k: s.value for k, s in a.signals.items()}
        res = assess(values, cal, a.flags)
        progress(1.0, "Done")
        return (render_html(res, a.signals, cal, a.transcript.segments, a.frames, a.probe.duration_s, a.flags),
                to_json(res, a.signals, a.flags))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def samples_from_data(data_dir: Path) -> dict:
    out = {}
    for p in sorted(Path(data_dir).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("label"):
            out[d["id"]] = {"label": d["label"], "values": {k: s["value"] for k, s in d["signals"].items()}}
    return out
```

- [ ] **Step 4: Run, verify pass** → `.venv/Scripts/python -m pytest tests/test_pipeline.py -v` → 3 passed. Then the whole suite: `.venv/Scripts/python -m pytest -q` → all pass.

- [ ] **Step 5: Write `scripts/extract_samples.py`** (local only; output in git-ignored `data/`)

```python
"""Run the pipeline on the local sample recordings and cache everything in data/ (git-ignored).
Stage caches let validate_speakers.py and calibrate.py iterate without re-running Whisper."""
import argparse, json, pickle, re, sys, tempfile, time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rater import media  # noqa: E402
from rater.pipeline import Config, Models, reliability_flags  # noqa: E402
from rater.signals import compute_signals  # noqa: E402
from rater.speakers import assign_roles, embed_segments  # noqa: E402
from rater.vision import run_vision  # noqa: E402
from rater.vtt import parse_vtt, to_segments  # noqa: E402

GROUPS = {"excellent": "Excellent", "good": "Good", "average": "Average", "weak": "Poor", "quality issue": "Poor", "demo": None}


def find_samples(root: Path):
    for folder, label in GROUPS.items():
        for k, mp4 in enumerate(sorted((root / folder).glob("*.mp4")), 1):
            key = (re.search(r"B\d{3}", mp4.name) or re.search(r"english|malayalam", mp4.name, re.I)).group(0).lower()
            vtt = next((v for v in (root / folder).glob("*.vtt") if key in v.name.lower()), None)
            yield f"{folder.replace(' ', '-')}-{k}", label, mp4, vtt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--teacher-sim", type=float, default=None)
    ap.add_argument("--cluster-threshold", type=float, default=None)
    a = ap.parse_args()
    cfg = Config(cpu_threads=a.threads)
    if a.teacher_sim is not None: cfg.teacher_sim = a.teacher_sim
    if a.cluster_threshold is not None: cfg.cluster_threshold = a.cluster_threshold
    models = Models(cfg)
    a.out.mkdir(exist_ok=True)
    for sid, label, mp4, vtt in find_samples(a.dataset):
        if a.only and sid not in a.only.split(","):
            continue
        cache = a.out / f"{sid}.stages.pkl"
        work = Path(tempfile.mkdtemp())
        t0 = time.time()
        probe = media.probe(mp4)
        audio = media.load_wav(media.extract_audio(mp4, work / "a.wav"))
        if cache.exists():
            st = pickle.loads(cache.read_bytes())
        else:
            tr = models.transcriber.transcribe(audio, cfg.asr_budget_s)
            emb = embed_segments(audio, tr.segments, models.embedder)
            frames = run_vision(media.extract_frames(mp4, work / "f", cfg.frame_every_s, 960, cfg.max_frames), models.faces)
            st = {"transcript": tr, "embeddings": emb, "frames": frames}
            cache.write_bytes(pickle.dumps(st))
        tr, emb, frames = st["transcript"], st["embeddings"], st["frames"]
        assign_roles(tr.segments, emb, cfg.teacher_sim, cfg.cluster_threshold)
        sig = compute_signals(tr, frames, audio, models.semantic)
        out = {"id": sid, "label": label, "probe": asdict(probe),
               "transcript": {**asdict(tr), "covered_s": tr.covered_s},
               "signals": {k: asdict(s) for k, s in sig.items()},
               "flags": reliability_flags(probe, tr, frames, len(emb)),
               "vtt_segments": [asdict(s) for s in to_segments(parse_vtt(vtt.read_text(encoding="utf-8")))] if vtt else []}
        (a.out / f"{sid}.json").write_text(json.dumps(out), encoding="utf-8")
        print(f"{sid:18s} {label or '-':9s} {probe.duration_s / 60:5.1f} min  {time.time() - t0:6.0f}s  segs={len(tr.segments)}")


if __name__ == "__main__":
    main()
```
Run in the background (it takes a while): `.venv/Scripts/python scripts/extract_samples.py "<dataset>" --threads 8`
Expected: one line per sample (12). `data/` now holds `*.json` and `*.stages.pkl`, and `git status` must show neither.

- [ ] **Step 6: Write `scripts/validate_speakers.py` and tune thresholds**

```python
"""Compare the voice-based teacher/child split with the Zoom .vtt speaker labels; sweep thresholds."""
import argparse, json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rater.signals import turns  # noqa: E402
from rater.speakers import assign_roles  # noqa: E402
from rater.types import Segment  # noqa: E402


def share(segs):
    t = sum(s.duration for s in segs if s.role == "teacher"); c = sum(s.duration for s in segs if s.role == "child")
    return t / max(t + c, 1e-9)


def switches_pm(segs, minutes):
    tn = turns(segs)
    return sum(1 for a, b in zip(tn, tn[1:]) if a.role != b.role) / max(minutes, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--sims", default="0.35,0.4,0.45,0.5,0.55,0.6")
    ap.add_argument("--clusters", default="0.5,0.6,0.7")
    ap.add_argument("--write", type=Path, default=None)
    a = ap.parse_args()
    rows = []
    for p in sorted(a.data.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d["vtt_segments"]:
            continue
        st = pickle.loads((a.data / f"{d['id']}.stages.pkl").read_bytes())
        vtt = [Segment(**s) for s in d["vtt_segments"]]
        vmin = (vtt[-1].end - vtt[0].start) / 60
        rows.append((d["id"], st, share(vtt), switches_pm(vtt, vmin)))
    best = None
    for cl in map(float, a.clusters.split(",")):
        for sim in map(float, a.sims.split(",")):
            errs = []
            for sid, st, vshare, _ in rows:
                assign_roles(st["transcript"].segments, st["embeddings"], sim, cl)
                errs.append(abs(share(st["transcript"].segments) - vshare))
            within = sum(e <= 0.10 for e in errs)
            print(f"cluster={cl:.2f} sim={sim:.2f}  within±0.10: {within}/{len(errs)}  mean|err|={sum(errs) / len(errs):.3f}")
            if best is None or (within, -sum(errs)) > (best[0], -best[1]):
                best = (within, sum(errs), cl, sim)
    print(f"BEST cluster_threshold={best[2]} teacher_sim={best[3]} ({best[0]}/{len(rows)} within ±0.10)")
    if a.write:
        lines = ["| Sample | Teacher share (Zoom labels) | Teacher share (app) | Switches/min (Zoom) | Switches/min (app) |", "|---|---|---|---|---|"]
        for sid, st, vshare, vsw in rows:
            assign_roles(st["transcript"].segments, st["embeddings"], best[3], best[2])
            segs = st["transcript"].segments
            lines.append(f"| {sid} | {vshare:.2f} | {share(segs):.2f} | {vsw:.1f} | {switches_pm(segs, st['transcript'].covered_s / 60):.1f} |")
        a.write.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
Run: `.venv/Scripts/python scripts/validate_speakers.py --write docs/speaker-validation.md`
Then set `Config.teacher_sim` and `Config.cluster_threshold` in `rater/pipeline.py` to the BEST values and re-run `extract_samples.py` (fast now: stages are cached) so the signals use the tuned split.
Expected: at least 9/12 within ±0.10 (success criterion 3). If not: try `--clusters 0.4,0.8` and the `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` model (delete `data/*.stages.pkl` before re-extracting). If it still fails, set `scored` to false for `turn_switches_pm`, `child_talk_share`, `answered_q_rate`, `child_spread` and `open_child_turns` by adding them to an `UNRELIABLE` set in `calibrate.py`, and say so in the README.

- [ ] **Step 7: Check the matchers on real text** (allowed: Chris approved snippets)

Print the evidence the matchers found for three labelled samples:
```bash
.venv/Scripts/python -c "import json,glob; [print(p, n, json.load(open(p,encoding='utf-8'))['signals'][n]) for p in sorted(glob.glob('data/*-1.json'))[:3] for n in ('open_rapport','homework','names_addressed','praise_pm','close_goodbye')]"
```
Tune `phrases.yaml`, `name_stoplist` and `Config.semantic_threshold` until the hits look right (true homework mentions found, no "Okay" names, rapport hits are real small talk). Re-run `extract_samples.py`. Keep notes of what changed for the explanation.

- [ ] **Step 8: Write `scripts/calibrate.py`**

```python
"""data/*.json -> rater/calibration.json (numbers only) + docs/validation.md."""
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rater.pipeline import samples_from_data  # noqa: E402
from rater.rubric import CRITERIA, assess, calibrate, leave_one_out  # noqa: E402
from rater.types import RATINGS  # noqa: E402

UNRELIABLE: set[str] = set()       # filled only if speaker validation fails (Task 12 Step 6)


def main():
    data = ROOT / "data"
    samples = samples_from_data(data)
    for s in samples.values():
        for n in UNRELIABLE:
            s["values"][n] = None
    cal = calibrate(samples)
    cal["samples"] = {sid: {"label": s["label"], "values": s["values"]} for sid, s in samples.items()}
    (ROOT / "rater" / "calibration.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")
    rows = leave_one_out(samples)
    acc = sum(r["pred"] == r["label"] for r in rows) / len(rows)
    near = sum(abs(RATINGS.index(r["pred"]) - RATINGS.index(r["label"])) <= 1 for r in rows) / len(rows)
    md = ["# Validation results", "", f"Leave-one-out on {len(rows)} labelled samples: **{acc:.0%} exact**, **{near:.0%} within one band**.", "",
          "| Sample | Rater label | Held-out score | Predicted |", "|---|---|---|---|"]
    md += [f"| {r['id']} | {r['label']} | {r['score']:.2f} | {r['pred']} |" for r in rows]
    md += ["", f"Band cut points (all 10 samples): {', '.join(f'{c:.2f}' for c in cal['cuts'])}", "",
           "## Which signals carried information", "", "| Criterion | Signal | Spearman ρ vs label | Used in score | Poor | Average | Good | Excellent |", "|---|---|---|---|---|---|---|---|"]
    for key, (label, _, names) in CRITERIA.items():
        for n in names:
            e = cal["signals"][n]; t = e["typical"]
            f = lambda v: "–" if v is None else f"{v:.2f}"
            md.append(f"| {label} | {n} | {e['rho']:+.2f} | {'yes' if e['scored'] else 'no'} | " + " | ".join(f(t.get(r)) for r in RATINGS) + " |")
    md += ["", "## Unlabelled demos (sanity check)", ""]
    for p in sorted(data.glob("demo-*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        res = assess({k: s["value"] for k, s in d["signals"].items()}, cal, d["flags"])
        md.append(f"- {d['id']}: {res.rating} ({res.score:.2f}, {res.confidence} confidence)" + (f" — flags: {'; '.join(d['flags'])}" if d["flags"] else ""))
    (ROOT / "docs" / "validation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:4 + len(rows) + 2]))


if __name__ == "__main__":
    main()
```
Run: `.venv/Scripts/python scripts/calibrate.py`
Expected: `rater/calibration.json` and `docs/validation.md` written; the leave-one-out table printed. Check `calibration.json` contains **only numbers and anonymous ids**: `grep -w -E "B[0-9]{3}" rater/calibration.json` and `grep -i -F -f submission/names.txt rater/calibration.json` both print nothing. (`submission/names.txt` is the git-ignored list of teacher and child names from the samples; write it now if it doesn't exist.)

- [ ] **Step 9: Commit**

```bash
git add rater/pipeline.py tests/test_pipeline.py scripts/extract_samples.py scripts/validate_speakers.py scripts/calibrate.py rater/calibration.json rater/phrases.yaml docs/validation.md docs/speaker-validation.md
git commit -m "feat: pipeline orchestration, sample calibration and validation results"
```

---

### Task 13: Ingest and the Gradio app

**Files:**
- Create: `rater/ingest.py`, `app.py`
- Test: `tests/test_ingest.py`, `tests/test_app.py`

**Interfaces:**
- Consumes: `Config`, `Models`, `run_job`, `load_calibration`
- Produces: `IngestError(ValueError)`, `classify_link(url) -> Literal["gdrive","http"]`, `fetch(upload_path: str | None, link: str | None, workdir: Path) -> Path`, `MAX_BYTES = 2 * 1024**3`; `app.assess_recording(upload, link, progress) -> tuple[str, str | None]`; `app.demo` (Gradio Blocks)

- [ ] **Step 1: Write failing tests**

`tests/test_ingest.py`:
```python
import pytest

from rater import ingest
from rater.ingest import IngestError, classify_link, fetch


def test_classify_links():
    assert classify_link("https://drive.google.com/file/d/abc123/view?usp=sharing") == "gdrive"
    assert classify_link("https://drive.google.com/open?id=abc123") == "gdrive"
    assert classify_link("https://example.com/class.mp4") == "http"


def test_rejects_youtube():
    with pytest.raises(IngestError, match="YouTube"):
        classify_link("https://www.youtube.com/watch?v=x")


def test_rejects_drive_folder_and_bad_scheme():
    with pytest.raises(IngestError, match="folder"):
        classify_link("https://drive.google.com/drive/folders/xyz")
    with pytest.raises(IngestError):
        classify_link("file:///etc/passwd")


def test_rejects_private_ip(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.0.0.5", 443))])
    with pytest.raises(IngestError, match="public"):
        fetch(None, "https://internal.example/x.mp4", tmp_path)


def test_rejects_html_response(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])

    class Resp:
        headers = {"content-type": "text/html; charset=utf-8"}
        def raise_for_status(self): pass
        def iter_content(self, n): yield b"<html>"
        def __enter__(self): return self
        def __exit__(self, *a): pass

    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: Resp())
    with pytest.raises(IngestError, match="web page"):
        fetch(None, "https://example.com/page", tmp_path)


def test_upload_wins_and_nothing_given(tmp_path):
    f = tmp_path / "v.mp4"; f.write_bytes(b"x")
    assert fetch(str(f), "https://example.com/x.mp4", tmp_path) == f
    with pytest.raises(IngestError, match="Upload"):
        fetch(None, "  ", tmp_path)
```
`tests/test_app.py`:
```python
import app


def test_assess_recording_reports_input_errors_without_crashing():
    html, path = app.assess_recording(None, "https://www.youtube.com/watch?v=x", progress=lambda *a, **k: None)
    assert "YouTube" in html and path is None


def test_ui_builds():
    assert app.demo is not None
```

- [ ] **Step 2: Run, verify fail** → `.venv/Scripts/python -m pytest tests/test_ingest.py tests/test_app.py -v` FAIL.

- [ ] **Step 3: Implement `rater/ingest.py`**

```python
"""Get the recording onto local disk: an upload, a Google Drive share link, or a direct public URL."""
from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlparse

import requests

MAX_BYTES = 2 * 1024 ** 3


class IngestError(ValueError):
    pass


def classify_link(url: str) -> Literal["gdrive", "http"]:
    u = urlparse(url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise IngestError("Please give an http(s) link to a video file, or upload the file.")
    host = u.hostname.lower()
    if host.endswith(("youtube.com", "youtu.be")):
        raise IngestError("YouTube links aren't supported. Please upload the file or use a Google Drive link.")
    if host in ("drive.google.com", "docs.google.com"):
        if "/folders/" in u.path:
            raise IngestError("That is a Drive folder. Please link the video file itself.")
        return "gdrive"
    return "http"


def _check_public(host: str) -> None:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise IngestError(f"Couldn't find the server '{host}'.") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise IngestError("That link doesn't point to a public server.")


def _download_http(url: str, dest: Path) -> Path:
    for _ in range(5):                       # follow redirects by hand so every hop is checked
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise IngestError("That link redirects somewhere that isn't a web address.")
        _check_public(u.hostname)
        with requests.get(url, stream=True, timeout=30, allow_redirects=False) as r:
            if getattr(r, "is_redirect", False):
                url = urljoin(url, r.headers.get("location", ""))
                continue
            r.raise_for_status()
            if "text/html" in r.headers.get("content-type", ""):
                raise IngestError("That link opens a web page, not a video file. Use a direct link or upload the file.")
            size = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise IngestError("The file is larger than 2 GB.")
                    f.write(chunk)
            return dest
    raise IngestError("That link redirects too many times.")


def _download_gdrive(url: str, dest: Path) -> Path:
    import gdown
    out = gdown.download(url, str(dest), quiet=True, fuzzy=True)
    if not out or not Path(out).exists() or Path(out).stat().st_size < 1024:
        raise IngestError("Couldn't download from Google Drive. Make sure the file is shared as 'Anyone with the link'.")
    return Path(out)


def fetch(upload_path: str | None, link: str | None, workdir: Path) -> Path:
    if upload_path:
        return Path(upload_path)
    if not link or not link.strip():
        raise IngestError("Upload a class recording or paste a link to one.")
    dest = workdir / "recording.mp4"
    kind = classify_link(link)
    return _download_gdrive(link.strip(), dest) if kind == "gdrive" else _download_http(link.strip(), dest)
```

- [ ] **Step 4: Implement `app.py`** (check the Gradio 6 migration notes first: in 6.x some `gr.Blocks` arguments such as `css`/`theme` moved to `launch()`; this file uses neither)

```python
"""Class Rater: rate an 8x8 chess-class recording from its audio and video (all models run locally)."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import gradio as gr

from rater.ingest import IngestError, fetch
from rater.media import MediaError
from rater.pipeline import Config, Models, run_job
from rater.rubric import load_calibration

CFG = Config()
MODELS = Models(CFG)
CAL = load_calibration()

INTRO = """# ♟️ Class Rater
Upload a recording of an online chess class (or paste a Google Drive / direct video link). The app listens to
and watches the class and rates it **Poor, Average, Good or Excellent**, with the evidence behind the rating.

**All processing happens on this server with open-source models. Nothing is sent to any outside AI service, and
the recording is deleted as soon as the report is ready.** An hour-long class takes about 10 minutes on this free CPU."""

HOW = """**How it works.** Speech is transcribed locally (Whisper), each stretch of speech is labelled teacher or child
by voice, and sampled frames are checked for the teacher's face, camera-off tiles and lighting. Twenty-three
measurements are grouped into five criteria taken from 8x8's own reviewer notes: opening & rapport (25%),
individual attention & interaction (25%), warmth & energy (20%), closing & homework (15%), presence & AV quality (15%).
Each measurement is scored against the values seen in labelled sample classes; measurements that didn't separate the
sample classes are shown but not scored.

**Limits.** Calibrated on only 10 labelled classes, so treat the rating as an informed second opinion. Wording-based
signals are weaker for non-English classes (speech is translated) and when only parts of a long class are transcribed.
The 8x8 backdrop, the teacher's identity and the class length are deliberately not used: they don't indicate quality."""


def assess_recording(upload, link, progress=gr.Progress()):
    workdir = Path(tempfile.mkdtemp(prefix="classrater_in_"))
    try:
        path = upload if isinstance(upload, str) or upload is None else getattr(upload, "name", None)
        progress(0.0, desc="Getting the recording")
        video = fetch(path, link, workdir)
        html, result = run_job(video, MODELS, CFG, CAL, lambda f, m: progress(f, desc=m))
        out = Path(tempfile.mkdtemp(prefix="classrater_out_")) / "class_assessment.json"
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        return html, str(out)
    except (IngestError, MediaError) as e:
        return f"<p style='color:#dc2626'><b>Couldn't assess this recording.</b> {e}</p>", None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        if upload and isinstance(upload, str):
            Path(upload).unlink(missing_ok=True)


with gr.Blocks(title="Class Rater") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        upload = gr.File(label="Class recording (video file)", file_types=["video"], type="filepath")
        link = gr.Textbox(label="…or a link", placeholder="https://drive.google.com/file/d/…  or a direct .mp4 URL")
    go = gr.Button("Assess the class", variant="primary")
    report = gr.HTML()
    download = gr.File(label="Full result (JSON)")
    with gr.Accordion("How it works and its limits", open=False):
        gr.Markdown(HOW)
    go.click(assess_recording, inputs=[upload, link], outputs=[report, download], concurrency_limit=1)

demo.queue(max_size=8)

if __name__ == "__main__":
    MODELS.warm_up()
    demo.launch()
```

- [ ] **Step 5: Run tests, verify pass** → `.venv/Scripts/python -m pytest -q` → all pass.

- [ ] **Step 6: Run the app locally on the mock class and on one real sample**

Run in the background: `.venv/Scripts/python app.py`, open `http://127.0.0.1:7860` in the browser pane, then:
1. Upload `mock/mock_class.mp4` and check that a report appears with a greeting in the first seconds and a homework mention near the end (about 01:40).
2. Upload one labelled sample (local only) and check the report against that sample's rater note.
3. Paste a YouTube link and check the friendly error.
Note the wall-clock time for the real sample in `docs/benchmark.md`. Stop the server by killing its whole process tree.

- [ ] **Step 7: Commit**

```bash
git add rater/ingest.py app.py tests/test_ingest.py tests/test_app.py docs/benchmark.md
git commit -m "feat: Gradio app with upload/Drive/URL ingest and safe link handling"
```

---

### Task 14: README, explanation, deployment, AI history

**Files:**
- Create: `README.md` (with HF Space front matter), `EXPLANATION.md`, `scripts/redact_history.py`
- Output (git-ignored): `submission/ai-history-redacted.md`, `submission/names.txt`

**Interfaces:**
- Consumes: `docs/validation.md`, `docs/speaker-validation.md`, `docs/benchmark.md`

- [ ] **Step 1: Write `README.md`**

Front matter (required by Hugging Face Spaces, harmless on GitHub):
```yaml
---
title: Class Rater
emoji: ♟️
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
---
```
Then these sections, in plain English:
1. **What it does** (3 lines) and the hosted link.
2. **How it works**: the pipeline diagram from the spec (§6), the five criteria and weights, and why it's a rubric (no cleared external AI, 10 samples, traceable evidence).
3. **Results**: the leave-one-out table and the speaker-validation summary, copied from `docs/validation.md` and `docs/speaker-validation.md`; the "which signals carried information" table.
4. **Signals that mislead**: backdrop (present almost everywhere), teacher identity (the app never reads names), brief camera-off moments (seen in an Excellent class), class length, raw amount of talk, each with the evidence from the calibration table.
5. **Run it locally**: `python -m venv .venv`, `pip install -r requirements.txt`, ffmpeg on PATH, `python app.py`. Recalibration: `scripts/extract_samples.py <dataset>` then `scripts/calibrate.py`.
6. **Privacy**: no external services, temp files deleted, no sample data in the repo.
7. **Limits** and **Models and licences** (Whisper MIT, WeSpeaker Apache-2.0, YuNet MIT, bge-small MIT).

- [ ] **Step 2: Write `EXPLANATION.md` (≤300 words)**

Structure: *Approach and why* (evidence rubric from the reviewer's notes; local models only because no service was cleared; 10 samples are too few to train on) · *What worked* (numbers from validation) · *What failed or surprised* (real findings from Tasks 12–13, e.g. Zoom audio share confusing the voice split, phrases that misfired) · *Main limitations* (10 samples, CPU time, non-English, heuristic names). Check: `python -c "print(len(open('EXPLANATION.md',encoding='utf-8').read().split()))"` → ≤ 300.

- [ ] **Step 3: Full test suite and a privacy sweep**

Run: `.venv/Scripts/python -m pytest -q` → all pass.
Run: `git ls-files | grep -i -E "\.(mp4|wav|vtt|srt|pkl|jpg|png)$|feedbacks|data/|submission/"` → no output.
Run: `git grep -n -w -E "B[0-9]{3}"` and `git grep -i -n -F -f submission/names.txt` → no matches in tracked files. Replace any batch ID with an `excellent-1`-style ID before committing.

- [ ] **Step 4: Commit** (with Chris's approval)

```bash
git add README.md EXPLANATION.md scripts/redact_history.py docs
git commit -m "docs: README, 300-word explanation, validation results"
```

- [ ] **Step 5: Deploy to the Hugging Face Space** (needs Chris: HF account, write token, OK to make it public)

Ask Chris for the token (he pastes it into an env var himself, not into chat): `$env:HF_TOKEN = "<token>"`. Then:
```bash
.venv/Scripts/python -c "from huggingface_hub import HfApi; api=HfApi(); r=api.create_repo('class-rater', repo_type='space', space_sdk='gradio', private=False, exist_ok=True); print(r)"
.venv/Scripts/python -c "from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='.', repo_id='<user>/class-rater', repo_type='space', ignore_patterns=['.venv/*','data/*','mock/*','submission/*','tests/*','docs/superpowers/*','*.pkl','*.mp4','.git/*'])"
```
Wait for the build (watch the Space logs). Expected: the Space shows the app.

- [ ] **Step 6: End-to-end on the live Space with the synthetic mock class only**

In the browser pane: open the Space, upload `mock/mock_class.mp4`, and confirm a report with the greeting and homework evidence. Then generate and upload a ~300 MB synthetic file to check large uploads:
`ffmpeg -f lavfi -i "testsrc2=size=1920x1080:rate=25" -f lavfi -i "sine=frequency=300" -t 600 -c:v libx264 -b:v 4M -c:a aac mock/big_synthetic.mp4`
Expected: the upload completes and the job finishes (low confidence and "no speech" are fine). Record the timings in `docs/benchmark.md`.

- [ ] **Step 7: Push to GitHub** (needs Chris's OK)

```bash
gh repo create class-rater --public --source . --remote origin --push
```

- [ ] **Step 8: Export and redact the AI history**

Export this Claude Code session (desktop app session export) to `submission/ai-history.md`. Write `submission/names.txt` (git-ignored) with every teacher and child name seen in the session, then:

`scripts/redact_history.py`:
```python
"""Redact names, emails and embedded images from an exported AI chat log. Usage: redact_history.py in.md names.txt out.md"""
import re, sys
from pathlib import Path

src, names_file, dst = map(Path, sys.argv[1:4])
text = src.read_text(encoding="utf-8")
names = sorted({n.strip() for n in names_file.read_text(encoding="utf-8").splitlines() if n.strip()}, key=len, reverse=True)
for n in names:
    text = re.sub(re.escape(n), "[name]", text, flags=re.I)
text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", text)
text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "[image removed]", text)
text = re.sub(r"data:image/[a-z]+;base64,[A-Za-z0-9+/=]+", "[image removed]", text)
dst.write_text(text, encoding="utf-8")
print(f"Redacted {len(names)} names -> {dst}")
```
Run it, then read the output and search it for the names list and for children's names again. Hand `submission/ai-history-redacted.md` to Chris; he decides whether it also goes in the repo.

- [ ] **Step 9: Submission checklist for Chris**

Hosted link · GitHub link · `EXPLANATION.md` text · redacted AI history file · note: "Free Space: if it has slept, it takes a few minutes to wake; an hour-long class takes about 10 minutes."
