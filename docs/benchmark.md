# ASR benchmark (Task 1)

faster-whisper 1.2.1, int8, `cpu_threads=2`, `beam_size=1`, VAD on, word timestamps on.
Input: 10 minutes (05:00–15:00) of one labelled sample class. Machine: laptop i7-12700H.

| Model | Time for 10 min audio | Realtime factor | Words | 60-min class (laptop) | 60-min class (Space estimate, ÷1.5) |
|---|---|---|---|---|---|
| base  | 36 s | ×16.7 | 1165 | 3.6 min | 5.4 min |
| small | 66 s | ×9.1  | 1106 | 6.6 min | 9.9 min |

Rule (spec §6.3): the largest size whose 60-minute estimate on the Space is ≤ 8 min.
`small` misses (9.9 min), `base` fits (5.4 min).

**Chosen: base, asr_budget_s=5300** (8 min × 60 × 16.7 ÷ 1.5 ≈ 5340 s of audio, rounded down):
classes up to ~88 minutes are transcribed in full; longer ones fall back to windows.

To be re-checked on the live Space with a long synthetic class (`make_mock_class.ps1 -Repeat 30`, ~52 min).
