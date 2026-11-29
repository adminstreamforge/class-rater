"""Class Rater, Streamlit front end (the hosted app on Streamlit Community Cloud)."""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path

import streamlit as st

from rater.pipeline import Config, Models
from rater.rubric import load_calibration
from rater.service import run_assessment
from rater.texts import HOW, NO_INPUT, PRIVACY, SAMPLE_HELP, SAMPLE_LINK, TAGLINE, WAIT

st.set_page_config(page_title="Class Rater", page_icon="♟️", layout="centered")


@st.cache_resource(show_spinner="Loading the models (first visit only)…")
def resources():
    cfg = Config()
    models = Models(cfg)
    models.warm_up()
    return cfg, models, load_calibration(), threading.Lock()   # one job at a time: 2 CPU cores, shared models


def use_sample():
    st.session_state["link"] = SAMPLE_LINK      # runs before the next script run, so the text box shows it


def assess(upload, link: str):
    cfg, models, cal, lock = resources()
    if not lock.acquire(blocking=False):
        st.info("Another class is being assessed right now. Yours will start as soon as it finishes.")
        lock.acquire()
    tmpdir = tempfile.mkdtemp(prefix="classrater_up_")
    try:
        path = None
        if upload is not None:
            path = os.path.join(tmpdir, "upload" + Path(upload.name).suffix.lower())
            with open(path, "wb") as f:
                f.write(upload.getbuffer())
        bar = st.progress(0.0, text="Getting the recording")
        result = run_assessment(path, link, models, cfg, cal, lambda frac, msg: bar.progress(min(max(frac, 0.0), 1.0), text=msg))
        bar.empty()
    finally:
        lock.release()
        shutil.rmtree(tmpdir, ignore_errors=True)
    st.divider()
    st.html(result.html)
    if result.json_path:
        st.download_button("Download the full result (JSON)", data=Path(result.json_path).read_bytes(),
                           file_name="class_assessment.json", mime="application/json", icon=":material/download:")


st.title("Class Rater")
st.markdown(TAGLINE)
st.caption(f":material/lock: {PRIVACY}")

upload = st.file_uploader("Class recording (video file)", type=["mp4", "mkv", "mov", "webm", "m4v", "avi"])
link = st.text_input("Or paste a link", key="link",
                     placeholder="A Google Drive share link or a direct .mp4 URL")

with st.container(horizontal=True, vertical_alignment="center"):
    go = st.button("Assess the class", type="primary", key="assess")
    st.button("Use the sample class", key="sample", on_click=use_sample, help=SAMPLE_HELP)
st.caption(WAIT)

if go:
    if upload is None and not (link or "").strip():
        st.warning(NO_INPUT)
    else:
        assess(upload, link)

with st.expander("How it works and its limits"):
    st.markdown(HOW)
