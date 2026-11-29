"""The framework-neutral job handler shared by the Streamlit (hosted) and Gradio (local) front ends."""
from rater import service
from rater.pipeline import Config


class _NoModels:
    pass


def run(path, link, monkeypatch=None):
    return service.run_assessment(path, link, _NoModels(), Config(), {}, lambda f, m: None)


def test_input_errors_are_reported_without_crashing():
    r = run(None, "https://www.youtube.com/watch?v=x")
    assert "YouTube" in r.html and r.json_path is None and not r.ok


def test_unreadable_file_is_reported_and_deleted(tmp_path):
    bad = tmp_path / "notes.mp4"; bad.write_text("not a video")
    r = run(str(bad), "")
    assert "could not be read as a video" in r.html and r.json_path is None
    assert not bad.exists()                       # the upload is deleted even when the job fails


def test_unexpected_error_gives_a_readable_message(monkeypatch, tmp_path):
    """Front ends show a blank error box for uncaught exceptions; the handler must always return a message."""
    f = tmp_path / "class.mp4"; f.write_bytes(b"x" * 10)
    def boom(*a, **k): raise RuntimeError("model exploded <script>")
    monkeypatch.setattr(service, "run_job", boom)
    r = run(str(f), "")
    assert "Something went wrong" in r.html and "<script>" not in r.html and r.json_path is None


def test_only_the_latest_result_file_is_kept(monkeypatch, tmp_path):
    """Result JSON holds transcript quotes; earlier jobs' files must not pile up on the server."""
    monkeypatch.setattr(service, "run_job", lambda *a, **k: ("<p>ok</p>", {"rating": "Good"}))
    for k in range(3):
        f = tmp_path / f"c{k}.mp4"; f.write_bytes(b"x")
        r = run(str(f), "")
    assert r.ok and len(list(service.OUT_DIR.glob("*.json"))) == 1
