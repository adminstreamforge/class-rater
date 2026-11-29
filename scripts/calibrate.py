"""data/*.json -> rater/calibration.json (numbers only) + docs/validation.md.

Usage: python scripts/calibrate.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rater.pipeline import samples_from_data  # noqa: E402
from rater.rubric import CRITERIA, assess, calibrate, leave_one_out  # noqa: E402
from rater.types import RATINGS  # noqa: E402

UNRELIABLE: set[str] = set()       # filled only if speaker validation fails (plan Task 12 Step 6)


def fmt(v) -> str:
    return "–" if v is None else f"{v:.2f}"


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
    md = ["# Validation results", "",
          f"Leave-one-out on {len(rows)} labelled samples (each one scored by a rubric calibrated on the other "
          f"{len(rows) - 1}): **{acc:.0%} exact**, **{near:.0%} within one band**.", "",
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
