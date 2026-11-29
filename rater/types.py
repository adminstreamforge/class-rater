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
    mixed_language: bool = False       # some windows heard another language, or the vote was close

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
