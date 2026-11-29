import app


def test_assess_recording_reports_input_errors_without_crashing():
    html, path, _ = app.assess_recording(None, "https://www.youtube.com/watch?v=x", progress=lambda *a, **k: None)
    assert "YouTube" in html and path is None


def test_assess_recording_reports_unreadable_file(tmp_path):
    bad = tmp_path / "notes.mp4"; bad.write_text("not a video")
    html, path, _ = app.assess_recording(str(bad), "", progress=lambda *a, **k: None)
    assert "could not be read as a video" in html and path is None
    assert not bad.exists()                       # the upload is deleted even when the job fails


def test_ui_builds():
    assert app.demo is not None


def test_unexpected_error_gives_a_readable_message(monkeypatch, tmp_path):
    """Gradio shows a blank 'Error' popup for uncaught exceptions; the handler must always return a message."""
    f = tmp_path / "class.mp4"; f.write_bytes(b"x" * 10)
    def boom(*a, **k): raise RuntimeError("model exploded <script>")
    monkeypatch.setattr(app, "run_job", boom)
    html, path, upload = app.assess_recording(str(f), "", progress=lambda *a, **k: None)
    assert "Something went wrong" in html and "<script>" not in html and path is None


def test_upload_box_is_cleared_after_each_job(tmp_path):
    bad = tmp_path / "notes.mp4"; bad.write_text("not a video")
    html, path, upload = app.assess_recording(str(bad), "", progress=lambda *a, **k: None)
    assert upload is None


def test_only_the_latest_result_file_is_kept(monkeypatch, tmp_path):
    """Result JSON holds transcript quotes; earlier jobs' files must not pile up on the server."""
    monkeypatch.setattr(app, "run_job", lambda *a, **k: ("<p>ok</p>", {"rating": "Good"}))
    for k in range(3):
        f = tmp_path / f"c{k}.mp4"; f.write_bytes(b"x")
        app.assess_recording(str(f), "", progress=lambda *a, **k: None)
    assert len(list(app.OUT_DIR.glob("*.json"))) == 1
