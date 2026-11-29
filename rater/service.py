"""One assessment job, independent of the web framework. Used by streamlit_app.py (hosted) and app.py (Gradio)."""
from __future__ import annotations

import html as html_lib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .ingest import IngestError, fetch
from .media import MediaError
from .pipeline import Config, run_job

OUT_DIR = Path(tempfile.mkdtemp(prefix="classrater_out_"))    # holds only the latest result JSON


@dataclass
class JobResult:
    html: str
    json_path: str | None
    ok: bool


def error_html(msg: str) -> str:
    return ("<div style='padding:10px 14px;border:1px solid color-mix(in srgb,#dc2626 45%,transparent);"
            "border-radius:8px;background:color-mix(in srgb,#dc2626 8%,transparent)'>"
            f"<b>Couldn't assess this recording.</b> {html_lib.escape(msg)}</div>")


def run_assessment(upload_path: str | None, link: str | None, models, cfg: Config, cal: dict,
                   progress: Callable[[float, str], None]) -> JobResult:
    """Fetch, analyse and report. Never raises: every failure becomes a readable message. The uploaded file and all
    intermediate files are deleted when the job ends; only the latest result JSON is kept (it holds quotes)."""
    workdir = Path(tempfile.mkdtemp(prefix="classrater_in_"))
    for old in OUT_DIR.glob("*"):
        old.unlink(missing_ok=True)
    try:
        progress(0.0, "Getting the recording")
        video = fetch(upload_path, link, workdir)
        html, result = run_job(video, models, cfg, cal, progress)
        out = OUT_DIR / "class_assessment.json"
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        return JobResult(html, str(out), True)
    except (IngestError, MediaError) as e:
        return JobResult(error_html(str(e)), None, False)
    except Exception as e:                  # never show a blank framework error; log the type only (no content)
        print(f"job failed: {type(e).__name__}", flush=True)
        return JobResult(error_html("Something went wrong while analysing this recording. Please try again, or try "
                                    "another file."), None, False)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        if upload_path:
            Path(upload_path).unlink(missing_ok=True)      # don't keep the uploaded recording around
