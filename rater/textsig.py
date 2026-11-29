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
_NOT_CHESS = re.compile(r"\bgood ?nights?\b")          # 'night' counts as a misheard knight, but not here
_VOC = [
    re.compile(r"(?:^|[.!?]\s+)([A-Z][a-z]{2,})\s*[,?!]"),   # "Riya, …" at the start of a sentence
    # (?i:...) keeps only the lead-in words case-insensitive; the name itself must be capitalised
    re.compile(r"\b(?i:yes|okay|ok|good|very good|thank you|thanks|hi|hello|bye|well done|excellent|great|come on)\s*,?\s+([A-Z][a-z]{2,})\b"),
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


def lesson_start_min(segments: list[Segment], t0: float, window_s: float = 60.0,
                     cap_min: float = 8.0) -> tuple[float | None, list[Evidence]]:
    marks = []
    for s in segments:
        text = _NOT_CHESS.sub(" ", s.text.lower())
        terms = [w for w in _WORD.findall(text) if w in _CHESS]
        marks.extend((s.start, w, s) for w in terms)
    marks.sort(key=lambda m: m[0])
    for k, (t, _, seg) in enumerate(marks):
        win = [m for m in marks[k:] if m[0] <= t + window_s]
        if len(win) >= 3 and len({m[1] for m in win}) >= 2:
            return min(cap_min, max(0.0, (t - t0) / 60.0)), [Evidence(t, quote(seg.text))]
    return None, []
