"""Class Rater: rate an 8x8 chess-class recording from its audio and video (all models run locally)."""
from __future__ import annotations

import html as html_lib
import json
import shutil
import tempfile
from pathlib import Path

import gradio as gr

from rater.ingest import IngestError, fetch
from rater.media import MediaError
from rater.pipeline import Config, Models, run_job
from rater.rubric import load_calibration

OUT_DIR = Path(tempfile.mkdtemp(prefix="classrater_out_"))    # holds only the latest result JSON
CFG = Config()
MODELS = Models(CFG)
CAL = load_calibration()

INTRO = """# ♟️ Class Rater
Upload a recording of an online chess class (or paste a Google Drive / direct video link). The app listens to and
watches the class and rates it **Poor, Average, Good or Excellent**, with the evidence behind the rating.

**Everything runs on this server with open-source models. Nothing is sent to any outside AI service, and the
recording is deleted as soon as the report is ready.** An hour-long class takes roughly 5–8 minutes on this free
CPU, so keep this tab open while it works."""

HOW = """**How it works.** Speech is transcribed locally (Whisper), each stretch of speech is labelled teacher or child by
voice, and sampled frames are checked for the teacher's face, camera-off tiles and lighting. Twenty-three measurements
are grouped into five criteria taken from 8x8's own reviewer notes, weighted by how often the notes raise them:
opening & rapport (20%), individual attention & interaction (23%), warmth & energy (17%), closing & homework (23%),
presence & AV quality (17%). Each measurement is scored against the values seen in labelled sample classes.
Measurements that the app could not take reliably, or that did not separate the sample classes, are shown but not
scored.

**Limits.** Calibrated on only 10 labelled classes, so treat the rating as an informed second opinion. Wording-based
signals are weaker for non-English classes (speech is translated) and when only parts of a very long class are
transcribed. The 8x8 backdrop, the teacher's identity and the class length are deliberately not used: they don't
indicate quality."""


def _error(msg: str) -> str:
    return f"<p style='color:#dc2626'><b>Couldn't assess this recording.</b> {html_lib.escape(msg)}</p>"


def assess_recording(upload, link, progress=gr.Progress()):
    """Returns (report HTML, result JSON path, None). The third output clears the upload box: the file is deleted
    after each job, so a second click must not reuse it."""
    workdir = Path(tempfile.mkdtemp(prefix="classrater_in_"))
    path = upload if isinstance(upload, str) or upload is None else getattr(upload, "name", None)
    for old in OUT_DIR.glob("*"):          # result files hold transcript quotes: keep only the latest
        old.unlink(missing_ok=True)
    try:
        progress(0.0, desc="Getting the recording")
        video = fetch(path, link, workdir)
        html, result = run_job(video, MODELS, CFG, CAL, lambda f, m: progress(f, desc=m))
        out = OUT_DIR / "class_assessment.json"
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        return html, str(out), None
    except (IngestError, MediaError) as e:
        return _error(str(e)), None, None
    except Exception as e:                  # never show Gradio's blank error box; log the type only (no content)
        print(f"job failed: {type(e).__name__}", flush=True)
        return _error("Something went wrong while analysing this recording. Please try again, or try another "
                      "file."), None, None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        if path:
            Path(path).unlink(missing_ok=True)      # don't keep the uploaded recording around


with gr.Blocks(title="Class Rater", delete_cache=(1800, 1800)) as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        upload = gr.File(label="Class recording (video file)", file_types=["video"], type="filepath")
        link = gr.Textbox(label="…or a link", placeholder="https://drive.google.com/file/d/…  or a direct .mp4 URL")
    go = gr.Button("Assess the class", variant="primary")
    report = gr.HTML()
    download = gr.File(label="Full result (JSON)")
    with gr.Accordion("How it works and its limits", open=False):
        gr.Markdown(HOW)
    # concurrency_limit=1: one job at a time (also keeps the shared models, e.g. YuNet's input size, race-free)
    go.click(assess_recording, inputs=[upload, link], outputs=[report, download, upload], concurrency_limit=1)

demo.queue(max_size=8)

if __name__ == "__main__":
    MODELS.warm_up()
    demo.launch()
