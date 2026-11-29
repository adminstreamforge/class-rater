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


def piece_bounds(audio: np.ndarray, a: float, b: float, max_s: float = 300.0,
                 search_s: float = 10.0) -> list[tuple[float, float]]:
    """Split [a, b] into contiguous pieces of about max_s, each cut at the quietest 0.1 s within search_s before or
    after the nominal cut. Whisper computes features for a whole call at once: a 45-minute call peaked at 3.5 GB."""
    bounds, start, frame = [], a, SR // 10
    while b - start > max_s:
        lo, hi = start + max_s - search_s, min(start + max_s + search_s, b)
        seg = audio[int(lo * SR): int(hi * SR)]
        n = len(seg) // frame
        cut = lo + (int(np.argmin((seg[: n * frame].reshape(n, frame) ** 2).mean(axis=1))) + 0.5) * 0.1 if n else start + max_s
        bounds.append((start, cut))
        start = cut
    bounds.append((start, b))
    return bounds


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

    def detect_language(self, audio: np.ndarray) -> tuple[str, float, bool]:
        """Probability-weighted vote over five 2-minute windows spread across the class. The opening alone misleads:
        an English class with Malayalam small talk at the start was detected as Malayalam (p=0.84)."""
        win = SR * 120
        starts = [int(f * (len(audio) - win)) for f in (0.1, 0.3, 0.5, 0.7, 0.9)] if len(audio) > win else [0]
        votes: dict[str, float] = {}
        windows: list[tuple[str, float]] = []
        for st in starts:
            # info is computed eagerly; the segment generator is never consumed, so no decoding cost.
            _, info = self.model.transcribe(audio[st: st + win], vad_filter=True, language=None)
            windows.append((info.language, float(info.language_probability)))
            votes[info.language] = votes.get(info.language, 0.0) + float(info.language_probability)
        lang = max(votes, key=votes.get)
        share = votes[lang] / (sum(votes.values()) or 1.0)
        mixed = share < 0.8 or any(other != lang and p >= 0.5 for other, p in windows)
        return lang, share, mixed

    def transcribe(self, audio: np.ndarray, budget_s: float,
                   on_progress: Callable[[float], None] | None = None) -> Transcript:
        duration = len(audio) / SR
        lang, prob, mixed = self.detect_language(audio)
        translate = lang != "en" and prob >= 0.5
        windows = plan_windows(duration, budget_s)
        total = sum(b - a for a, b in windows) or 1.0
        done, segments = 0.0, []
        pieces = [p for a, b in windows for p in piece_bounds(audio, a, b)]
        for a, b in pieces:
            chunk = audio[int(a * SR): int(b * SR)]
            segs, _ = self.model.transcribe(
                chunk, language=lang if translate else "en", task="translate" if translate else "transcribe",
                vad_filter=True, word_timestamps=True, beam_size=1, condition_on_previous_text=False)
            # No hotwords/initial_prompt: on real class audio they made Whisper base 3x slower and drop words.
            for s in segs:
                words = [(a + w.start, a + w.end, w.word) for w in (s.words or [])]
                segments.extend(split_on_pauses(words) if words else [Segment(a + s.start, a + s.end, s.text.strip())])
                if on_progress:
                    on_progress(min(1.0, (done + s.end) / total))
            done += b - a
        return Transcript(lang, prob, translate, "full" if len(windows) == 1 else "windows", windows, segments,
                          mixed_language=mixed)
