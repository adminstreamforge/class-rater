"""Compare the voice-based teacher/child split with the Zoom .vtt speaker labels; sweep thresholds.

Usage: python scripts/validate_speakers.py [--write docs/speaker-validation.md]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rater.signals import turns  # noqa: E402
from rater.speakers import assign_roles  # noqa: E402
from rater.types import Segment  # noqa: E402


def share(segs):
    t = sum(s.duration for s in segs if s.role == "teacher")
    c = sum(s.duration for s in segs if s.role == "child")
    return t / max(t + c, 1e-9)


def switches_pm(segs, minutes):
    tn = turns(segs)
    return sum(1 for a, b in zip(tn, tn[1:]) if a.role != b.role) / max(minutes, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--gaps", default="0.1,0.15,0.2")
    ap.add_argument("--clusters", default="0.35,0.4,0.45,0.5")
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
        for gap in map(float, a.gaps.split(",")):
            errs = []
            for sid, st, vshare, _ in rows:
                assign_roles(st["transcript"].segments, st["embeddings"], cl, gap)
                errs.append(abs(share(st["transcript"].segments) - vshare))
            within = sum(e <= 0.10 for e in errs)
            print(f"cluster={cl:.2f} min_gap={gap:.2f}  within±0.10: {within}/{len(errs)}  mean|err|={sum(errs) / len(errs):.3f}")
            if best is None or (within, -sum(errs)) > (best[0], -best[1]):
                best = (within, sum(errs), cl, gap)
    print(f"BEST cluster_threshold={best[2]} min_gap={best[3]} ({best[0]}/{len(rows)} within ±0.10, "
          f"mean|err|={best[1] / len(rows):.3f})")
    if a.write:
        lines = [f"# Speaker split vs Zoom speaker labels",
                 "",
                 f"Best thresholds: cluster_threshold={best[2]}, min_gap={best[3]}: "
                 f"**{best[0]}/{len(rows)}** samples within ±0.10 teacher talk share (target ≥ 9/12).",
                 "",
                 "| Sample | Teacher share (Zoom labels) | Teacher share (app) | Switches/min (Zoom) | Switches/min (app) |",
                 "|---|---|---|---|---|"]
        for sid, st, vshare, vsw in rows:
            assign_roles(st["transcript"].segments, st["embeddings"], best[2], best[3])
            segs = st["transcript"].segments
            lines.append(f"| {sid} | {vshare:.2f} | {share(segs):.2f} | {vsw:.1f} | "
                         f"{switches_pm(segs, st['transcript'].covered_s / 60):.1f} |")
        a.write.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
