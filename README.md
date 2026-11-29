# Class Rater

Upload a recording of an 8x8 online chess class for children (or paste a Google Drive / direct link) and the app
rates it **Poor, Average, Good or Excellent**, with timestamped evidence and concrete suggestions.

**Hosted app:** https://class-rater-koamyskfzvctc979uy3gdc.streamlit.app/ (Streamlit Community Cloud, free tier: if nobody has opened it for a while it sleeps;
click "wake up" and give it a minute).

No recording to hand? Click **Use the sample class** in the app, or paste this link: it is a **synthetic** two-minute
class made with computer voices (`scripts/make_mock_class.ps1`), so no real people are involved:
`https://raw.githubusercontent.com/adminstreamforge/class-rater/main/samples/mock_class.mp4`

Everything runs inside the app's own server with open-source models. No recording, transcript, audio or frame is sent
to any outside AI service, and each recording is deleted as soon as its report is ready.

## How it works

```
upload / link
   │
   ▼
ingest ──► media ──► speech-to-text ──► who is speaking ──┐
            │                                             ├──► 23 signals ──► rubric ──► report
            └──────► frames ──► faces / camera / light ───┘
```

1. **Media**: ffmpeg extracts 16 kHz mono audio and one keyframe about every 6 seconds.
2. **Speech-to-text**: faster-whisper (`base`, int8, CPU) with voice-activity detection. The language is decided by
   a vote across five windows of the class; non-English speech is translated to English, and mixed or uncertain
   language is flagged. Classes longer than about 88 minutes are transcribed in windows (opening, closing and
   samples in between).
3. **Who is speaking**: a speaker-embedding model (WeSpeaker ResNet34, ONNX) fingerprints each stretch of speech;
   the voice with the most speech is the teacher, other voices are children, and long stretches of another single
   voice are treated as a played video. The app never reads anyone's name.
4. **On screen**: OpenCV's YuNet face detector checks the full frame and Zoom's top-right speaker thumbnail; frames
   are classed as screen share, full-screen speaker or camera-off tile; face brightness and sharpness are measured.
5. **Signals**: 23 measurements, each with evidence (timestamp + quote or number), grouped into five criteria taken
   from 8x8's own reviewer notes, weighted by how many of the 10 notes raise each one:

   | Criterion | Weight | Examples of what is measured |
   |---|---|---|
   | Opening & rapport | 20% | greetings and children's voices in the first 6 minutes, small talk and introductions, how soon chess starts |
   | Individual attention & interaction | 23% | teacher↔child turn switches per minute, children's share of talk, children called by name, questions answered |
   | Warmth & energy | 17% | specific praise per minute, voice liveliness (pitch and loudness variation), pace |
   | Closing & homework | 23% | homework set, recap, a proper goodbye |
   | Presence & AV quality | 17% | teacher's face visible while teaching, camera-off time, lighting, sharpness, dead air, clipping |

   Rapport is spotted both by phrase lists and by meaning, using a small local sentence-embedding model
   (bge-small, ONNX). Homework is phrase-only (see below why) and counts only when set in the last 15 minutes.
6. **Rubric**: each signal is scored 0–4 against the median values of the labelled Poor / Average / Good /
   Excellent sample classes; criterion scores are averaged and weighted; cut points between the classes' mean
   scores give the band. A signal is **shown but not scored** when either check fails:
   - *measurement check*: the app must rank the labelled classes like the same signal computed from Zoom's own
     speaker-labelled transcript (Spearman ≥ 0.6);
   - *label check*: the signal must rank the classes in the rater's order (Spearman ≥ 0.3).

   Confidence drops near a band edge, when less than half of the criteria could be measured, and with reliability
   flags (translation or mixed language, partial transcription, few frames, no voice split, a possible one-to-one
   class where the child may out-talk the teacher). A recording where nothing can be measured is shown as
   "Not rated" rather than "Poor".

**Why a rubric and not an LLM or a trained classifier?** The organiser cleared no external AI service, so a hosted
LLM was out; a small local LLM on a free CPU is slow and can invent observations; and ten labelled classes are too
few to train a classifier that does more than memorise them. A calibrated rubric uses the reviewer's own criteria,
and every claim in the report can be traced to a moment in the class.

## Results on the sample classes

All numbers come from running the app's own pipeline on the 10 labelled recordings locally
(details: [docs/validation.md](docs/validation.md), [docs/speaker-validation.md](docs/speaker-validation.md)).

**Leave-one-out** (each class rated by a rubric calibrated on the other nine): the held-out scores rank the classes
in the rater's order with Spearman ρ = **+0.58**, which is the real evidence that the rating carries signal. Exact
band accuracy is **3/10** and **8/10 are within one band**, which on its own does not beat guessing: always answering
"Poor" gets 4/10 exact, and always answering "Average" gets 8/10 within one band. Both Excellent classes are
recognised; two classes are missed by two bands (a Good class rated Poor, a Poor class rated Good). Poor and Average
are the hardest to tell apart (mean scores 1.24 and 1.54 out of 4; Good 2.07, Excellent 3.08). With two examples
per band all of this is indicative, not proof.

**What carried information** (ρ with the rater's order, in the expected direction):

| Signal | ρ | | Signal | ρ |
|---|---|---|---|---|
| children's turns in the first 6 minutes | +0.72 | | questions per minute | +0.66 |
| rapport / introductions before the lesson | +0.70 | | homework set in the last 15 minutes | +0.54 |
| teacher↔child turn switches per minute | +0.56 | | dead air (less is better) | +0.54 |

**Signals that mislead or don't help**, and are deliberately not scored:

- **The 8x8 backdrop**: the reviewer notes it as present in seven of the ten classes, weak ones included, and absent in only one, so it barely separates them. Not measured.
- **The teacher's identity**: the demo teachers also teach labelled classes. The app never reads a name.
- **Greeting count** (ρ +0.26): every teacher says hello; what separates classes is small talk and introductions.
- **Children called by name** (ρ +0.08): measured reliably (it agrees with Zoom's transcripts at 0.71), but
  teachers in every band do it, including weak ones.
- **Voice pitch variation** (ρ −0.61): the opposite of the "energetic voice" intuition. In mixed Zoom audio it
  mostly picks up children and played videos, so it is shown but not scored.
- **Children's share of talk, answered questions, spread of children's talk**: the app could not measure these
  the way Zoom's transcript does (agreement ≤ 0.44), so they are shown only.
- **Class length**: the longest class (89 minutes) is a Poor one.

**Teacher vs child voices**: teacher talk share is within ±0.10 of Zoom's speaker labels for 7 of 12 classes
(mean error 0.094). Children's short replies on a mixed Zoom track are the hard part.

**Speed and memory**: on the hosted app a 47-minute synthetic class (`test-media` release) took about 5 minutes end
to end, but real classes are much slower: a real 45-minute class took 19 minutes at 2 CPU threads on a laptop
(13 transcribing, 4 separating voices), so expect 20 minutes or more on the free host. Speech is transcribed in
pieces of about 5 minutes, cut at quiet moments: decoding a 45-minute class in one call peaked at 3.5 GB and the free
host (about 2.7 GB) killed the app; in pieces the same class peaks under 1 GB.

## What went wrong along the way (and became tests)

- A chess-vocabulary hint for Whisper fixed "knight" on a synthetic class but, on real audio, made transcription
  3.2× slower and lost 29% of the words. Removed; "night" is read as the piece in the text step instead.
- The language check listened to the opening only and called an English class with Malayalam small talk
  "Malayalam". It now votes across five windows of the class.
- "Homework" mentions in one Average class were all the teacher *asking about last week's homework*; the rater
  wanted homework *given*. Homework now counts only when set in the last 15 minutes.
- The sentence-meaning model rated "now let us solve a puzzle" as more homework-like than a real homework line,
  so homework detection is phrase-only; meaning-based matching is kept for rapport, where it works.
- A played video's narrator was being counted as a child; voices that talk in long unbroken runs are now media.
- After deploying: every Google Drive link failed, because gdown 6 dropped an argument the code passed and a
  catch-all reported it as a sharing problem. Drive files now download through Drive's direct link. And a real
  45-minute class crashed the hosted app by running out of memory (see Speed and memory).

## Run it locally

Needs Python 3.11 and ffmpeg on the PATH.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # macOS/Linux: .venv/bin/python
.venv/Scripts/python -m streamlit run streamlit_app.py      # the hosted front end, http://localhost:8501
.venv/Scripts/python app.py                                  # or the Gradio front end, http://127.0.0.1:7860
```

Both front ends are thin: they call `rater/service.py`, which runs one job and never raises.

Tests (synthetic data only): `pip install -r requirements-dev.txt` then `python -m pytest`.

Re-calibrating on your own labelled recordings (folders named `excellent/`, `good/`, `average/`, `weak/`,
`quality issue/`, each with `.mp4` and optional Zoom `.vtt`):

```bash
python scripts/extract_samples.py "<dataset folder>"     # writes data/ (git-ignored)
python scripts/validate_speakers.py --write docs/speaker-validation.md
python scripts/calibrate.py                              # writes rater/calibration.json + docs/validation.md
```

`scripts/make_mock_class.ps1` builds a synthetic two-voice class with Windows text-to-speech for safe end-to-end tests.

## Hosting

Hosted on Streamlit Community Cloud from this repository (`streamlit_app.py`, Python 3.11; `packages.txt` installs
ffmpeg). The app runs one assessment at a time on the free tier's 2 CPU cores. It was first built for a free
Hugging Face Space, but Hugging Face now requires a paid plan for Gradio Spaces, so the Gradio front end (`app.py`)
is kept for local use.

## Privacy

- No external AI services; all models run in-process.
- Uploaded and downloaded recordings and all intermediate files (audio, frames) are deleted when the job ends,
  and only the latest result file is kept (Gradio's file cache is purged every 30 minutes when running `app.py`).
- No sample recording, transcript, frame or name is in this repository. `rater/calibration.json` holds only
  numbers keyed by anonymous ids (`excellent-1`, `weak-2`, …).

## Models and licences

| Model | Use | Licence |
|---|---|---|
| Whisper base (via faster-whisper / CTranslate2) | speech-to-text | MIT |
| WeSpeaker ResNet34-LM (ONNX, via sherpa-onnx) | speaker embeddings | Apache-2.0 |
| YuNet (OpenCV Zoo) | face detection | MIT |
| BAAI bge-small-en-v1.5 (via fastembed) | sentence meaning | MIT |
