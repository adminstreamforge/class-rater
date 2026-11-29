"""Evidence rubric: calibrate on labelled samples, score signals 0-4, weight criteria, band the total."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .types import RATINGS, Rating

# Weights = share of the 10 rater notes (feedbacks.pdf) that raise each criterion: opening 6, interaction 7,
# warmth 5, closing & homework 7, presence 5 (backdrop-only mentions excluded: it is present in almost every class).
NOTE_COUNTS = {"opening": 6, "interaction": 7, "warmth": 5, "closing": 7, "presence": 5}
CRITERIA: dict[str, tuple[str, float, list[str]]] = {
    "opening": ("Opening & rapport", NOTE_COUNTS["opening"] / 30,
                ["open_greeting", "open_child_turns", "open_rapport", "lesson_start_min"]),
    "interaction": ("Individual attention & interaction", NOTE_COUNTS["interaction"] / 30,
                    ["turn_switches_pm", "child_talk_share", "names_addressed", "questions_pm", "answered_q_rate",
                     "child_spread"]),
    "warmth": ("Warmth & energy", NOTE_COUNTS["warmth"] / 30, ["praise_pm", "pitch_var_st", "loudness_var_db", "teacher_wpm"]),
    "closing": ("Closing & homework", NOTE_COUNTS["closing"] / 30, ["homework", "close_recap", "close_goodbye"]),
    "presence": ("Presence & AV quality", NOTE_COUNTS["presence"] / 30,
                 ["teacher_face_pct", "camera_off_pct", "face_luma", "face_sharpness", "dead_air_pct", "audio_clip_pct"]),
}
DIRECTION = {n: 1 for _, _, sigs in CRITERIA.values() for n in sigs}
DIRECTION.update(camera_off_pct=-1, dead_air_pct=-1, audio_clip_pct=-1)
MIN_RHO, MIN_SAMPLES = 0.3, 6
DEFAULT_CUTS = [1.5, 2.25, 3.0]
NOT_RATED = "Not rated"
MIN_COVERAGE = 0.5          # below this share of criterion weight measured, confidence is low
CALIBRATION_PATH = Path(__file__).with_name("calibration.json")


def isotonic(xs: list[float]) -> list[float]:
    """Pool-adjacent-violators: the closest non-decreasing sequence (equal weights)."""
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
    """Piecewise-linear 0-4 score: the four group anchors map to 0.5/1.5/2.5/3.5, half a step of headroom each end."""
    a = [float(x) for x in anchors]
    step = (a[3] - a[0]) / 6.0
    xs, ys = [a[0] - step, *a, a[3] + step], [0.0, 0.5, 1.5, 2.5, 3.5, 4.0]
    px: list[float] = []
    py: list[list[float]] = []
    for x, y in zip(xs, ys):           # tied anchors (isotonic pooling) share one point: no cliff
        if px and abs(x - px[-1]) <= 1e-12:
            py[-1].append(y)
        else:
            px.append(x)
            py.append([y])
    return float(np.interp(v, px, [float(np.mean(g)) for g in py]))


def _spearman(x: list[float], y: list[float]) -> float:
    from scipy.stats import spearmanr
    r = spearmanr(x, y).statistic
    return 0.0 if r is None or not math.isfinite(r) else float(r)


def _finite(v) -> bool:
    return v is not None and math.isfinite(float(v))


def calibrate(samples: dict) -> dict:
    """samples: {id: {"label": Rating, "values": {signal: float|None}}} -> calibration dict (JSON-safe)."""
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
    by: dict[str, list[float]] = {r: [] for r in RATINGS}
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


def rate(score: float, cuts: list[float]) -> str:
    if not math.isfinite(score):
        return NOT_RATED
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
    rating: str                 # a Rating, or NOT_RATED when nothing could be measured
    score: float
    confidence: str
    criteria: dict
    signal_scores: dict
    flags: list[str] = field(default_factory=list)


def coverage(crit: dict, cal: dict) -> float:
    """Share of the total criterion weight that could actually be scored for this recording."""
    total = sum(c["weight"] for c in cal["criteria"].values())
    return sum(c["weight"] for k, c in cal["criteria"].items() if crit.get(k) is not None) / (total or 1.0)


def assess(values: dict, cal: dict, flags: list[str]) -> Assessment:
    total, crit, sig = overall(values, cal)
    conf = confidence(total, cal["cuts"], flags)
    if coverage(crit, cal) < MIN_COVERAGE:
        conf = "low"
    return Assessment(rate(total, cal["cuts"]), total, conf, crit, sig, list(flags))
