"""data/*.json -> rater/calibration.json (numbers only) + docs/validation.md.

Usage: python scripts/calibrate.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from rater.pipeline import samples_from_data  # noqa: E402
from rater.rubric import CRITERIA, assess, calibrate, leave_one_out  # noqa: E402
from rater.signals import compute_signals  # noqa: E402
from rater.types import RATINGS, Segment, Transcript  # noqa: E402

# Measurement check: a transcript-based signal is trusted only if the app ranks the labelled classes the way the
# same signal computed from Zoom's speaker-labelled transcript does. (Prosody and video signals have no Zoom
# ground truth and rely on the label check in rubric.calibrate alone.)
TRANSCRIPT_SIGNALS = ["open_greeting", "open_child_turns", "open_rapport", "lesson_start_min", "turn_switches_pm",
                      "child_talk_share", "names_addressed", "questions_pm", "answered_q_rate", "child_spread",
                      "praise_pm", "teacher_wpm", "homework", "close_recap", "close_goodbye"]
MIN_AGREEMENT = 0.6


def zoom_agreement(data: Path) -> dict[str, float]:
    app, zoom = {n: [] for n in TRANSCRIPT_SIGNALS}, {n: [] for n in TRANSCRIPT_SIGNALS}
    for p in sorted(data.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d["label"] or not d["vtt_segments"]:
            continue
        vs = [Segment(**s) for s in d["vtt_segments"]]
        zs = compute_signals(Transcript("en", 1.0, False, "full", [(0.0, vs[-1].end)], vs), [], np.zeros(16000, np.float32))
        for n in TRANSCRIPT_SIGNALS:
            app[n].append(d["signals"][n]["value"])
            zoom[n].append(zs[n].value)
    out = {}
    for n in TRANSCRIPT_SIGNALS:
        pairs = [(a, z) for a, z in zip(app[n], zoom[n]) if a is not None and z is not None]
        r = spearmanr([a for a, _ in pairs], [z for _, z in pairs]).statistic if len(pairs) >= 6 else float("nan")
        out[n] = float(r) if np.isfinite(r) else 0.0
    return out


def fmt(v) -> str:
    return "–" if v is None else f"{v:.2f}"


def main():
    data = ROOT / "data"
    samples = samples_from_data(data)
    agreement = zoom_agreement(data)
    UNRELIABLE = {n for n, r in agreement.items() if r < MIN_AGREEMENT}
    cal = calibrate({sid: {"label": s["label"], "values": {k: (None if k in UNRELIABLE else v) for k, v in s["values"].items()}}
                     for sid, s in samples.items()})
    full = calibrate(samples)
    for n in UNRELIABLE:                    # keep their typical values for the report table, but never score them
        typical = full["signals"][n]
        cal["signals"][n].update(typical=typical["typical"], rho=typical["rho"], n=typical["n"], scored=False,
                                 note="shown only: the app did not rank classes like Zoom's speaker-labelled transcript")
    cal["samples"] = {sid: {"label": s["label"], "values": s["values"]} for sid, s in samples.items()}
    (ROOT / "rater" / "calibration.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")
    rows = leave_one_out({sid: {"label": s["label"], "values": {k: (None if k in UNRELIABLE else v) for k, v in s["values"].items()}}
                          for sid, s in samples.items()})
    acc = sum(r["pred"] == r["label"] for r in rows) / len(rows)
    near = sum(abs(RATINGS.index(r["pred"]) - RATINGS.index(r["label"])) <= 1 for r in rows) / len(rows)
    rank_rho = float(spearmanr([RATINGS.index(r["label"]) for r in rows], [r["score"] for r in rows]).statistic)
    labels = [r["label"] for r in rows]
    base = {c: (sum(lab == c for lab in labels), sum(abs(RATINGS.index(c) - RATINGS.index(lab)) <= 1 for lab in labels))
            for c in RATINGS}
    far = [r for r in rows if abs(RATINGS.index(r["pred"]) - RATINGS.index(r["label"])) >= 2]
    md = ["# Validation results", "",
          f"Leave-one-out on {len(rows)} labelled samples (each one scored by a rubric calibrated on the other "
          f"{len(rows) - 1}): **{acc:.0%} exact**, **{near:.0%} within one band**; the held-out scores rank the classes "
          f"in the rater's order with Spearman ρ = **{rank_rho:+.2f}**.", "",
          "**Compare with trivial answers:** " + "; ".join(f"always '{c}' gets {e}/{len(rows)} exact, {n}/{len(rows)} within one band"
                                                         for c, (e, n) in base.items()) + ". "
          "So exact and within-one-band accuracy alone do not beat guessing; the evidence that the rating carries "
          f"signal is the rank correlation. Two-band misses: {', '.join(f'{r[chr(105)+chr(100)]} ({r[chr(108)+chr(97)+chr(98)+chr(101)+chr(108)]} rated {r[chr(112)+chr(114)+chr(101)+chr(100)]})' for r in far) or 'none'}.", "",
          f"Mean in-sample score per band: " + ", ".join(f"{k} {v:.2f}" for k, v in cal.get("group_means", {}).items()) + ".", "",
          "| Sample | Rater label | Held-out score | Predicted |", "|---|---|---|---|"]
    md += [f"| {r['id']} | {r['label']} | {r['score']:.2f} | {r['pred']} |" for r in rows]
    md += ["", f"Band cut points (calibrated on all {len(rows)}): {', '.join(f'{c:.2f}' for c in cal['cuts'])}", "",
           "## Which signals carried information", "",
           "Spearman ρ between each signal and the rater's label order (Poor < Average < Good < Excellent). "
           "A signal is used in the score only when ρ ≥ 0.3 in the expected direction.", "",
           "| Criterion | Signal | ρ vs label | Used | Poor | Average | Good | Excellent |",
           "|---|---|---|---|---|---|---|---|"]
    for key, (label, _, names) in CRITERIA.items():
        for n in names:
            e = cal["signals"][n]
            t = e["typical"]
            md.append(f"| {label} | {n} | {e['rho'] * e['direction']:+.2f} | {'yes' if e['scored'] else 'no'} | "
                      + " | ".join(fmt(t.get(r)) for r in RATINGS) + " |")
    md += ["", "ρ is shown with the expected direction applied (camera-off, dead air and clipping count lower-is-better).",
           "", "## Measurement check against Zoom's speaker-labelled transcripts", "",
           f"Each transcript-based signal was also computed from Zoom's own transcript, where every line names its speaker. "
           f"A signal is trusted only if the app ranks the 10 labelled classes the same way (Spearman ≥ {MIN_AGREEMENT}); "
           "untrusted signals are shown in reports but never scored.", "",
           "| Signal | App vs Zoom ρ | Trusted |", "|---|---|---|"]
    md += [f"| {n} | {r:+.2f} | {'yes' if n not in UNRELIABLE else 'no'} |" for n, r in agreement.items()]
    md += ["",
           "", "## Unlabelled demos (sanity check)", ""]
    for p in sorted(data.glob("demo-*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        res = assess({k: s["value"] for k, s in d["signals"].items()}, cal, d["flags"])
        md.append(f"- {d['id']}: {res.rating} ({res.score:.2f}, {res.confidence} confidence)"
                  + (f" — flags: {'; '.join(d['flags'])}" if d["flags"] else ""))
    (ROOT / "docs" / "validation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:6 + len(rows)]))


if __name__ == "__main__":
    main()
