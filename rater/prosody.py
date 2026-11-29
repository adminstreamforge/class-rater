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
    """Spread of the teacher's pitch in semitones (robust: p10-p90). Higher = livelier voice."""
    import librosa
    vals: list[float] = []
    for ch in _teacher_chunks(audio, segments, 1.0):
        if len(ch) < SR // 2:
            continue
        f0 = librosa.yin(ch, fmin=75, fmax=500, sr=SR, frame_length=1024)
        rms = librosa.feature.rms(y=ch, frame_length=1024, hop_length=256)[0][: len(f0)]
        n = min(len(f0), len(rms))
        f0, rms = f0[:n], rms[:n]
        keep = (rms > 0.5 * np.median(rms)) & (f0 > 76) & (f0 < 499)
        vals.extend(12 * np.log2(f0[keep] / 55.0))
    return _robust_spread(np.asarray(vals)) if len(vals) >= 50 else None


def loudness_var_db(audio: np.ndarray, segments: list[Segment]) -> float | None:
    """Spread of the teacher's loudness across utterances, in dB."""
    levels = [20 * np.log10(np.sqrt(np.mean(ch ** 2)) + 1e-9) for ch in _teacher_chunks(audio, segments, 0.5) if len(ch)]
    return _robust_spread(np.asarray(levels)) if len(levels) >= 2 else None


def clip_fraction(audio: np.ndarray) -> float:
    return float(np.mean(np.abs(audio) >= 0.98)) if len(audio) else 0.0
