import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("redact_history", Path(__file__).resolve().parents[1] / "scripts" / "redact_history.py")
redact_history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(redact_history)


def test_redacts_names_emails_and_images():
    text = ("Teacher Asha Rao greeted ASHA's pupils; mail me at someone@example.co.in\n"
            "![frame](frames/sheet1.png) and data:image/png;base64,iVBORw0KGgo=")
    out = redact_history.redact(text, ["Asha Rao", "Asha"])
    assert "Asha" not in out and "ASHA" not in out and "someone@example" not in out
    assert out.count("[name]") == 2 and "[email]" in out and out.count("[image removed]") == 2


def test_longer_names_replaced_first():
    assert redact_history.redact("Riya Sen and Riya", ["Riya", "Riya Sen"]) == "[name] and [name]"
