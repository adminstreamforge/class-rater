"""Run the pipeline on the local sample recordings and cache everything in data/ (git-ignored).
Stage caches (*.stages.pkl) let validate_speakers.py and calibrate.py iterate without re-running Whisper.

Usage: python scripts/extract_samples.py "<dataset folder>" [--threads 8] [--only excellent-1,weak-2]
"""
import argparse
import json
import pickle
import re
import sys
import tempfile
import time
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

GROUPS = {"excellent": "Excellent", "good": "Good", "average": "Average", "weak": "Poor", "quality issue": "Poor",
          "demo": None}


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
    ap.add_argument("--cluster-threshold", type=float, default=None)
    a = ap.parse_args()
    cfg = Config(cpu_threads=a.threads)
    if a.cluster_threshold is not None:
        cfg.cluster_threshold = a.cluster_threshold
    models = Models(cfg)
    a.out.mkdir(exist_ok=True)
    for sid, label, mp4, vtt in find_samples(a.dataset):
        if a.only and sid not in a.only.split(","):
            continue
        cache = a.out / f"{sid}.stages.pkl"
        t0 = time.time()
        probe = media.probe(mp4)
        with tempfile.TemporaryDirectory(prefix="classrater_sample_") as tmp:   # confidential audio + frames
            work = Path(tmp)
            audio = media.load_wav(media.extract_audio(mp4, work / "a.wav"))
            if cache.exists():
                st = pickle.loads(cache.read_bytes())
            else:
                tr = models.transcriber.transcribe(audio, cfg.asr_budget_s)
                emb = embed_segments(audio, tr.segments, models.embedder)
                frames = run_vision(media.extract_frames(mp4, work / "f", cfg.frame_every_s, 960, cfg.max_frames),
                                    models.faces)
                st = {"transcript": tr, "embeddings": emb, "frames": frames}
                cache.write_bytes(pickle.dumps(st))
        tr, emb, frames = st["transcript"], st["embeddings"], st["frames"]
        assign_roles(tr.segments, emb, cfg.cluster_threshold, cfg.min_gap)
        sig = compute_signals(tr, frames, audio, models.semantic)
        out = {"id": sid, "label": label, "probe": asdict(probe),
               "transcript": {**asdict(tr), "covered_s": tr.covered_s},
               "signals": {k: asdict(s) for k, s in sig.items()},
               "flags": reliability_flags(probe, tr, frames, len(emb)),
               "vtt_segments": [asdict(s) for s in to_segments(parse_vtt(vtt.read_text(encoding="utf-8")))] if vtt else []}
        (a.out / f"{sid}.json").write_text(json.dumps(out), encoding="utf-8")
        print(f"{sid:18s} {label or '-':9s} {probe.duration_s / 60:5.1f} min  {time.time() - t0:6.0f}s  "
              f"segs={len(tr.segments)} lang={tr.language}", flush=True)


if __name__ == "__main__":
    main()
