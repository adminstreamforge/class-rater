"""Class Rater, Gradio front end (local use). The hosted app is streamlit_app.py; both call rater.service."""
from __future__ import annotations

import gradio as gr

from rater.pipeline import Config, Models
from rater.rubric import load_calibration
from rater.service import run_assessment
from rater.texts import HOW, INTRO, TRY_IT

CFG = Config()
MODELS = Models(CFG)
CAL = load_calibration()


def assess_recording(upload, link, progress=gr.Progress()):
    """Returns (report HTML, result JSON path, None). The third output clears the upload box: the file is deleted
    after each job, so a second click must not reuse it."""
    path = upload if isinstance(upload, str) or upload is None else getattr(upload, "name", None)
    r = run_assessment(path, link, MODELS, CFG, CAL, lambda f, m: progress(f, desc=m))
    return r.html, r.json_path, None


with gr.Blocks(title="Class Rater", delete_cache=(1800, 1800)) as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        upload = gr.File(label="Class recording (video file)", file_types=["video"], type="filepath")
        link = gr.Textbox(label="…or a link", placeholder="https://drive.google.com/file/d/…  or a direct .mp4 URL")
    gr.Markdown(TRY_IT)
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
