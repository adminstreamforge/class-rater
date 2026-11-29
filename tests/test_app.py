"""Thin front ends: they only wire widgets to rater.service (whose behaviour is tested in test_service.py)."""
import app


def test_gradio_handler_returns_three_outputs_and_clears_the_upload(tmp_path):
    bad = tmp_path / "notes.mp4"; bad.write_text("not a video")
    html, path, upload = app.assess_recording(str(bad), "", progress=lambda *a, **k: None)
    assert "could not be read as a video" in html and path is None and upload is None
    assert not bad.exists()


def test_gradio_ui_builds():
    assert app.demo is not None


def test_streamlit_page_runs_and_reports_a_bad_link():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    assert not at.exception
    at.text_input[0].input("https://www.youtube.com/watch?v=x").run()
    at.button[0].click().run()
    assert not at.exception
    shown = " ".join(str(el.proto) for el in at.get("html"))
    assert "YouTube" in shown


def test_streamlit_sample_button_fills_the_link():
    from streamlit.testing.v1 import AppTest
    from rater.texts import SAMPLE_LINK
    at = AppTest.from_file("../streamlit_app.py", default_timeout=60).run()
    at.button(key="sample").click().run()
    assert not at.exception and at.text_input(key="link").value == SAMPLE_LINK


def test_streamlit_asks_for_input_before_loading_models():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../streamlit_app.py", default_timeout=60).run()
    at.button(key="assess").click().run()
    assert not at.exception
    assert "recording or paste a link" in at.warning[0].value
