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
