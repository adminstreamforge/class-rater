# Class Rater — design spec

**Date:** 2026-11-29 · **Status:** approved in chat, awaiting review of this written version
**Challenge:** Humaniti AI, "Can You Teach AI to Recognise a Great Class?" (24-hour window from 2026-11-29 02:49 UTC)

## 1. Goal

A hosted web app that takes a recording of an 8x8 online chess class for children, rates it
**Poor, Average, Good or Excellent**, and backs the rating with specific, timestamped
observations. The organiser will test it on a recording we have not seen.

**Submission:** the hosted link, a GitHub repo with a short README, the AI-assistant
conversation history (redacted), and an explanation of at most 300 words.
**Scoring weights:** assessment quality 35%, problem-solving and use of AI 30%,
working app and code 25%, clarity 10%.

## 2. Decisions taken (with Chris, 2026-11-29)

| Question | Decision |
|---|---|
| Which external AI services are cleared? | **None.** Open-source models only, running locally or inside the app's own server. No third-party AI API ever sees a recording, transcript, audio or frame. |
| Where does the hosted app run? | **Free Hugging Face Space** (CPU basic: 2 vCPU, 16 GB RAM). |
| May Claude look at sample content during development? | **Yes, frames and snippets**, sparingly, for tuning detectors. The app itself still uses no external AI. |
| How are signals turned into a rating? | **Evidence rubric (approach A)**, not a trained classifier or an LLM judge. |

## 3. Constraints

- **Confidentiality.** Recordings, `.vtt` transcripts, extracted audio, frames and
  `feedbacks.pdf` never enter git, the Space's files, or any public link. The live Space is
  tested only with a synthetic mock class, never with a sample recording.
- **CPU only on the Space.** Target 10 minutes or less end to end for a 60-minute class.
- **Ten labelled samples** (2 Excellent, 2 Good, 2 Average, 4 Poor = `weak` + `quality issue`),
  plus 2 unlabelled demos. Anything calibrated on them is indicative, not proven.
- **Rate the class, not the teacher.** The pipeline works from the video alone and never
  reads the teacher's name, so it cannot learn "this teacher = good".
- **Budget.** The brief expects 4–5 hours. Must-haves come first; stretch goals are listed in §12.

## 4. Success criteria

1. The hosted Space accepts an upload or a link, processes an unseen ~60-minute class in
   10 minutes or less, and returns a rating with evidence. A 90-minute class may take longer
   but still completes.
2. Every observation carries a timestamp, a quote or a measured number. A criterion with no
   evidence says "not enough evidence", never a generic line.
3. Teacher-vs-children speaker split agrees with the Zoom transcripts' speaker labels:
   teacher talk share within **±0.10** on at least 9 of the 12 samples.
4. Leave-one-out accuracy on the 10 labelled samples is reported honestly, with ±1-band
   accuracy alongside. No target number is promised, because 10 samples cannot support one.
5. Unit tests pass, using synthetic data only.
6. README, a 300-word-or-less explanation, and a redacted AI history are ready to submit.

## 5. What the data showed

- **8x8 is a chess school.** Most of each class is a screen-shared chessboard (lichess,
  chess.com, ChessKid). The current speaker appears in a small thumbnail at the top right.
  The teacher appears full-frame in front of the 8x8 backdrop mostly at the start and end.
- **Camera-off tiles** (a name on black) occur even in an Excellent class, so camera-off is
  measured by duration, not presence.
- **Transcript signals separate Excellent cleanly and overlap below it** (Zoom `.vtt`s,
  speaker-labelled):

  | Signal | Excellent | Good | Average | Poor (4) |
  |---|---|---|---|---|
  | Teacher↔child turn switches / min | 10.2, 11.7 | 2.1, 11.4 | 2.5, 5.9 | 3.6–9.6 |
  | Teacher share of talk time | 0.59, 0.63 | 0.82, 0.57 | 0.90, 0.77 | 0.66–0.78 |
  | Praise words / min | 0.8, 1.2 | 0.1, 1.3 | 0.3, 0.2 | 0.1–1.1 |
  | Child turns in first 5 min | 42, 36 | 24, 19 | 6, 17 | 11–29 |

- **What the rater rewards** (`feedbacks.pdf`): rapport and a warm opening, time for new
  joiners to introduce themselves, a proper close, calling on children one by one, homework,
  energetic and pleasant tone, face visible with enough light, the branded backdrop (present
  almost everywhere, so only its absence carries information).

## 6. Architecture

```
upload / link
   │
   ▼
ingest ──► media ──► asr ──► speakers ──┐
            │                            ├──► signals ──► rubric ──► report ──► Gradio UI
            └──────► vision ─────────────┘
```

Each stage is one module in `rater/` with a small, typed interface. Stages pass plain
dataclasses, so each can be unit-tested with synthetic inputs.

### 6.1 `ingest` — get the video onto disk
- `fetch(source) -> Path`, where `source` is an uploaded file path or a URL.
- Google Drive share links go through `gdown`. The file must be shared "anyone with the link".
- Other `http(s)` URLs are streamed to disk with a 2 GB cap.
- YouTube and other platforms: rejected with a clear message.
- Everything lives in a per-job temp directory, deleted in a `finally` block.

### 6.2 `media` — probe, audio, frames
- `probe(video) -> ProbeInfo(duration_s, width, height, fps, has_audio)` via `ffprobe`.
- `extract_audio(video) -> Path`: 16 kHz mono WAV via `ffmpeg -vn`.
- `extract_frames(video) -> list[Frame(t, path)]`: keyframes only (`-skip_frame nokey`),
  scaled to 960 px wide, thinned to about one every 6 s, at most 900 frames.

### 6.3 `asr` — speech to text (faster-whisper, int8, CPU)
- Built-in Silero VAD filters silence. Word timestamps are on.
- **Language:** detected first. Non-English speech (e.g. the Malayalam demo) runs with
  Whisper's `translate` task. The report flags transcript-based signals as less reliable.
- **Model size:** picked by a benchmark at 2 CPU threads. The largest of `small`/`base` that
  transcribes a 60-minute class in 8 minutes or less wins.
- **Fallback when full transcription is too slow** (from the benchmark, or because the class
  is long): transcribe the first 12 minutes, the last 10 minutes, and evenly spaced 2-minute
  windows up to the time budget. Signals are normalised by minutes covered. The report states
  the coverage.
- Segments are split at pauses of 0.4 s or more using word timestamps, so a child's short
  reply is not merged into the teacher's sentence.
- Output: `Transcript(language, mode, covered_s, segments=[Segment(start, end, text)])`.

### 6.4 `speakers` — who is speaking
- A speaker-embedding model (WeSpeaker ResNet34 in ONNX, or an equivalent picked by
  validation) embeds each segment of 0.5 s or more.
- Agglomerative clustering on cosine distance. The cluster with the most total speech time is
  the **teacher**; every other segment is a **child**. Segments too short to embed inherit the
  label of the nearest-in-time embedded segment from a different turn, or stay `unknown`.
- The clustering threshold is tuned against the `.vtt` speaker labels on the 12 samples
  (success criterion 3). The `.vtt` files are used only for this validation, never at inference.
- **Fallback:** if validation misses the target, speaker-based signals are marked unscored and
  the rubric leans on text signals (questions, names, praise).

### 6.5 `vision` — what is on screen
- Per frame, a kind: `share` (detailed page or board), `speaker` (large face),
  `camera_off` (mostly dark, little centred text), or `other`.
- The OpenCV **YuNet** face detector runs on the full frame and on the upscaled top-right
  thumbnail region that Zoom shows during screen share.
- Per detected face: brightness (median luma), sharpness (Laplacian variance, size-normalised).
- Output: `Frame(t, kind, face_full, face_thumb, face_luma, face_sharpness)`.

### 6.6 `signals` — measurements with evidence
Every signal is `Signal(name, value: float | None, evidence: list[Evidence(t, text)])`.
`value=None` means not measurable for this recording (e.g. no faces found anywhere).

| Criterion | Signal | Definition |
|---|---|---|
| **Opening & rapport** | `open_greeting` | Teacher greeting phrases (hello, hi, good evening, how are you, welcome) in the first 6 min after first speech |
| | `open_child_turns` | Child turns in that window |
| | `open_rapport` | Teacher segments in the first 8 min that match rapport or introduction prototypes ("how was your day", "introduce yourself", "tell me your name") by phrase or by sentence-embedding similarity |
| | `lesson_start_min` | Minutes from first speech until chess vocabulary density reaches ≥3 terms within a 60 s window. Capped at 8 |
| **Individual attention & interaction** | `turn_switches_pm` | Teacher↔child label changes per covered minute |
| | `child_talk_share` | Child speech seconds ÷ all speech seconds |
| | `names_addressed` | Distinct names the teacher uses in direct address (vocative patterns: "Riya, can you…", "yes Arjun", "very good Kabir"), seen at least twice, excluding a stoplist of common and chess words |
| | `questions_pm` | Teacher segments containing a question, per covered minute |
| | `answered_q_rate` | Share of teacher questions followed by a child turn within 8 s |
| | `child_spread` | Share of 5-minute blocks with speech that contain at least one child turn |
| **Warmth & energy** | `praise_pm` | Specific praise phrases per covered minute (well done, excellent, very good, great job, super, brilliant, awesome, perfect). Plain "good" and "okay" do not count |
| | `pitch_var_st` | Standard deviation of teacher F0 in semitones (voiced frames, teacher segments) |
| | `loudness_var_db` | Standard deviation of teacher RMS level in dB |
| | `teacher_wpm` | Words per minute in teacher segments |
| **Closing & homework** | `homework` | Homework mentions anywhere (phrase or embedding match), with timestamps |
| | `close_recap` | Recap phrases ("today we learned", "what did we learn") in the last 10 min |
| | `close_goodbye` | Goodbye phrases (bye, see you, next class, take care) in the last 5 min of speech |
| **Presence & AV quality** | `teacher_face_pct` | Share of frames during teacher speech with a face (full frame or thumbnail) |
| | `camera_off_pct` | Share of frames classed `camera_off` |
| | `face_luma` | Median face brightness |
| | `face_sharpness` | Median face sharpness |
| | `dead_air_pct` | Share of class time in silences longer than 20 s |
| | `audio_clip_pct` | Share of audio samples at or near full scale |

The sentence-embedding model is small and local (e.g. `BAAI/bge-small-en-v1.5` via
`fastembed`, ONNX). Phrase lists and prototypes live in one data file, so they are easy to
read and tune.

### 6.7 `rubric` — signals to rating
- **Calibration** (`scripts/calibrate.py`, run locally) reads the signal values the pipeline
  produced for the 10 labelled samples and writes `rater/calibration.json`:
  - per signal: anchors = median value of each group (Poor, Average, Good, Excellent), made
    monotone with isotonic regression; direction; Spearman ρ against the label order;
    `scored` = ρ ≥ 0.3 in the expected direction (a weak bar, chosen because n = 10);
  - band cut points: midpoints between adjacent groups' mean overall scores.
- **Signal score (0–4):** piecewise-linear through the anchors at 0.5, 1.5, 2.5 and 3.5,
  extrapolating half a step past the ends, clamped to 0–4.
- **Criterion score:** mean of its scored signals. A criterion with none drops out and the
  weights renormalise.
- **Overall:** weighted mean. Weights: opening & rapport 0.25, interaction 0.25,
  warmth & energy 0.20, closing & homework 0.15, presence & AV 0.15.
- **Confidence:** high when the score is at least 0.35 from the nearest cut and there are no
  reliability flags; low when it is within 0.15 of a cut or there are 2 or more flags;
  medium otherwise. Flags: non-English speech, partial transcription, under 20 usable frames,
  speaker split unavailable, audio under 10 minutes.
- **Leave-one-out validation:** for each labelled sample, recalibrate on the other 9
  (anchors, signal selection, cut points), then score the held-out one. Report accuracy and
  ±1-band accuracy per sample in `docs/validation.md`.
- **Signals that mislead** are named in the README and the explanation, with evidence from
  the calibration table: the 8x8 backdrop (present almost everywhere), teacher identity,
  brief camera-off moments, class length, raw amount of talk.

### 6.8 `report` — what the user reads
- **Headline:** rating, score out of 4, confidence, and one sentence naming the top strength
  and the biggest gap.
- **Per criterion:** score bar and 2–4 bullets marked ✅ strength or ⚠️ improvement, each
  with a timestamp and a short quote or number. "Not enough evidence" when nothing qualifies.
- **What would raise this rating:** the 2–3 weakest scored signals as concrete suggestions,
  in the rater's vocabulary.
- **Timeline:** per minute, teacher vs child speech and camera state, with markers for the
  greeting, the homework mention and the goodbye. Inline SVG, no charting dependency.
- **Signals table:** each raw value next to the typical value for each band.
- **Reliability notes:** the flags behind the confidence level.
- **Download:** the full result as JSON.

## 7. App

- **Gradio** (Blocks). It suits long jobs on Spaces: a job queue, live progress, and no
  200 MB upload cap.
- Inputs: a video upload, or a link field (Google Drive or a direct URL). One "Assess" button.
- A progress bar names each stage. The page states the expected wait (about 10 minutes for an
  hour-long class on the free CPU).
- The queue runs one job at a time.
- A "How it works and its limits" panel explains the rubric, the confidentiality stance and
  the known limits.
- Models load once at startup, so the first job does not pay the download.

## 8. Privacy

- All job files sit in a temp directory removed in a `finally` block. No content is logged.
  The Space has no persistent storage.
- `.gitignore` blocks video, audio, `.vtt`, `.srt`, `feedbacks.pdf`, `data/`, `frames/`
  and `submission/`.
- The only committed product of calibration is numbers: thresholds and per-sample signal
  values, keyed `excellent-1`, `weak-2`… with no names.
- Tests use synthetic data only.
- The live Space is tested with a **synthetic mock class**: Windows' built-in text-to-speech
  with two voices (teacher and "student") over a chessboard image.

## 9. Repo layout

```
class-rater/                 (sibling of the dataset folder, own git repo)
├── app.py                   Gradio entry point (HF Space app_file)
├── rater/
│   ├── ingest.py  media.py  asr.py  speakers.py  vision.py
│   ├── signals.py  rubric.py  report.py  pipeline.py
│   ├── phrases.yaml         phrase lists and embedding prototypes
│   └── calibration.json     committed thresholds (numbers only)
├── scripts/
│   ├── extract_samples.py   run the pipeline on the local samples → data/ (git-ignored)
│   ├── calibrate.py         data/ → rater/calibration.json + docs/validation.md
│   ├── validate_speakers.py speaker split vs .vtt labels
│   └── make_mock_class.ps1  synthetic test clip (Windows TTS)
├── tests/                   pytest, synthetic fixtures only
├── requirements.txt  packages.txt (ffmpeg)
├── README.md                Space metadata header + how to run + results + limits
├── EXPLANATION.md           ≤300 words
└── docs/                    spec, plan, validation results
```

## 10. Testing

- **Unit tests (test-first)** for VTT parsing, phrase and name detection, turn and window
  maths, signal definitions, the scoring curve, calibration, band cuts, confidence, and report
  rendering. All on synthetic inputs.
- **Validation runs** on the local samples: speaker split vs `.vtt` (criterion 3),
  leave-one-out table (criterion 4), the two demos as a sanity check.
- **End to end locally** on one real sample through `app.py`.
- **End to end on the live Space** with the synthetic mock class only. Upload path checked
  with a large synthetic file of about 300 MB.

## 11. Deployment and deliverables

- The Space uses the Gradio SDK on CPU basic, public so evaluators can use it. **Needs from
  Chris:** a free Hugging Face account and a write token, and his OK before the Space goes
  public.
- GitHub repo under Chris's account, public. **Needs Chris's OK before the push.** Per his git
  rule, nothing is committed or pushed without his explicit approval.
- **AI history:** this session exported and redacted (the early transcript excerpt, children's
  and teachers' names, email, frames), delivered as a separate file in git-ignored
  `submission/`. Chris decides whether it also goes in the repo.
- **Explanation:** `EXPLANATION.md`, 300 words or less, covering approach and why, what
  worked or failed, and the main limits.
- **Free-tier note in the submission:** a Space idle for 48 hours sleeps and takes a few
  minutes to wake.

## 12. Stretch goals (only after everything above works)

1. 8x8 backdrop detection (logo matching in the teacher's frame).
2. A small local LLM (e.g. a 1.5–3B instruct model via llama.cpp) writing a summary paragraph
   from the structured evidence, never inventing evidence.

## 13. Risks

| Risk | Mitigation |
|---|---|
| Whisper too slow on 2 vCPU | Benchmark first; windowed transcription fallback; coverage shown in the report |
| Speaker split unreliable on mixed Zoom audio | Validate against `.vtt` labels; fall back to text-only interaction signals |
| Overfitting 10 samples | Few anchors per signal, weak selection bar, honest leave-one-out, weights set by the rater's notes, not fitted |
| Unseen recording in another language | Whisper translate, reliability flag, lower confidence |
| Large uploads to the Space | Gradio streaming upload; tested with a ~300 MB synthetic file; link input as an alternative |
| Free Space asleep when evaluators visit | Wakes on visit; noted in the submission |
