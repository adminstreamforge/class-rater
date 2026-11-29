"""Time faster-whisper sizes at 2 CPU threads on 10 minutes of a local sample. Prints numbers only."""
import argparse, subprocess, tempfile, time, wave
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--start", type=float, default=300)
ap.add_argument("--seconds", type=float, default=600)
ap.add_argument("--sizes", default="base,small")
a = ap.parse_args()

with tempfile.TemporaryDirectory(prefix="classrater_bench_") as tmp:     # sample audio is confidential: removed
    wav = Path(tmp) / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a.start), "-t", str(a.seconds), "-i", a.video,
                    "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
    with wave.open(str(wav)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
for size in a.sizes.split(","):
    m = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=2)
    t = time.time()
    segs, _ = m.transcribe(audio, vad_filter=True, word_timestamps=True, beam_size=1, condition_on_previous_text=False)
    n = sum(len(s.words or []) for s in segs)
    el = time.time() - t
    print(f"{size}: {el:.0f}s for {a.seconds/60:.0f} min audio -> x{a.seconds/el:.1f} realtime, {n} words; "
          f"60-min class ~ {60*el/a.seconds:.1f} min", flush=True)
