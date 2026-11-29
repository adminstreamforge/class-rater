import app


def test_assess_recording_reports_input_errors_without_crashing():
    html, path = app.assess_recording(None, "https://www.youtube.com/watch?v=x", progress=lambda *a, **k: None)
    assert "YouTube" in html and path is None


def test_assess_recording_reports_unreadable_file(tmp_path):
    bad = tmp_path / "notes.mp4"; bad.write_text("not a video")
    html, path = app.assess_recording(str(bad), "", progress=lambda *a, **k: None)
    assert "could not be read as a video" in html and path is None
    assert not bad.exists()                       # the upload is deleted even when the job fails


def test_ui_builds():
    assert app.demo is not None
