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
from rater.texts import HOW, INTRO, TRY_IT

st.set_page_config(page_title="Class Rater", page_icon="♟️", layout="centered")


@st.cache_resource(show_spinner="Loading the models (first visit only)…")
def resources():
    cfg = Config()
    models = Models(cfg)
    models.warm_up()
    return cfg, models, load_calibration(), threading.Lock()   # one job at a time: 2 CPU cores, shared models


st.markdown(INTRO)
upload = st.file_uploader("Class recording (video file)", type=["mp4", "mkv", "mov", "webm", "m4v", "avi"])
link = st.text_input("…or a link", placeholder="https://drive.google.com/file/d/…  or a direct .mp4 URL")
st.caption(TRY_IT)

if st.button("Assess the class", type="primary"):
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
    st.html(result.html)
    if result.json_path:
        st.download_button("Download the full result (JSON)", data=Path(result.json_path).read_bytes(),
                           file_name="class_assessment.json", mime="application/json")

with st.expander("How it works and its limits"):
    st.markdown(HOW)
