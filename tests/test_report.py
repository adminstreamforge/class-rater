from rater.report import bullets, headline, render_html, timeline_svg, tips, to_json
from rater.rubric import Assessment
from rater.signals import SIGNAL_NAMES
from rater.types import Evidence, FrameInfo, Segment, Signal


def cal():
    sig = {n: {"direction": -1 if n in ("camera_off_pct", "dead_air_pct", "audio_clip_pct") else 1, "scored": True,
               "anchors": [0, 1, 2, 3], "typical": {"Poor": 0, "Average": 1, "Good": 2, "Excellent": 3}} for n in SIGNAL_NAMES}
    return {"signals": sig, "cuts": [1.5, 2.25, 3.0]}


def signals(homework=0.0):
    s = {n: Signal(n, 1.0) for n in SIGNAL_NAMES}
    s["homework"] = Signal("homework", homework, [Evidence(1720, "“For homework solve the puzzles”")] if homework else [])
    s["open_greeting"] = Signal("open_greeting", 3.0, [Evidence(41, "“Hello everyone!”")])
    return s


def assessment(**kw):
    crit = {"opening": 3.2, "interaction": 2.0, "warmth": 2.4, "closing": 0.9, "presence": None}
    sc = {n: 2.0 for n in SIGNAL_NAMES} | {"homework": 0.5, "open_greeting": 3.5}
    base = dict(rating="Good", score=2.6, confidence="medium", criteria=crit, signal_scores=sc, flags=[])
    base.update(kw)
    return Assessment(**base)


def test_bullets_carry_evidence_and_markers():
    b = bullets("opening", signals(), assessment(), cal())
    assert b[0].startswith("✅") and "00:41" in b[0] and "Hello everyone" in b[0]
    hw = bullets("closing", signals(), assessment(), cal())
    assert any(x.startswith("⚠️") and "No homework" in x for x in hw)


def test_report_says_not_enough_evidence():
    b = bullets("presence", {n: Signal(n, None) for n in SIGNAL_NAMES}, assessment(), cal())
    assert b == ["• Not enough evidence in this recording to judge this."]


def test_tips_target_weakest_signals():
    t = tips(assessment(), signals())
    assert len(t) == 3 and "homework" in t[0].lower()


def test_headline_names_strength_and_gap():
    h = headline(assessment())
    assert "Opening & rapport" in h and "Closing & homework" in h


def test_timeline_svg_and_html_and_json():
    segs = [Segment(0, 30, "a", "teacher"), Segment(30, 40, "b", "child")]
    frames = [FrameInfo(12, "camera_off", False, False)]
    svg = timeline_svg(segs, frames, 120, {"homework": 90})
    assert svg.startswith("<svg") and "homework" in svg
    html = render_html(assessment(), signals(1.0), cal(), segs, frames, 120, ["Transcribed 2 of 2 minutes."])
    assert "Good" in html and "Transcribed 2 of 2 minutes." in html and "<script" not in html
    j = to_json(assessment(), signals(), ["n"])
    assert j["rating"] == "Good" and j["signals"]["homework"]["value"] == 0.0


def test_tips_come_from_different_criteria():
    """Two tips about rapport (lesson start + open_rapport) read as repetition; one tip per criterion."""
    a = assessment(signal_scores={n: 3.0 for n in SIGNAL_NAMES} | {"lesson_start_min": 0.2, "open_rapport": 0.3,
                                                                    "praise_pm": 0.5, "homework": 0.9})
    t = tips(a, signals())
    assert len(t) == 3 and sum("rapport" in x.lower() for x in t) == 1 and "homework" in t[2].lower()


def test_marker_near_right_edge_is_right_aligned():
    svg = timeline_svg([Segment(0, 30, "a", "teacher")], [], 600, {"goodbye": 590})
    assert 'text-anchor="end"' in svg and ">goodbye<" in svg


def test_homework_zero_wording_matches_what_is_measured():
    b = bullets("closing", signals(), assessment(), cal())
    assert any("No homework set at the end of the class" in x for x in b)


def test_not_rated_report_renders():
    a = assessment(rating="Not rated", score=float("nan"), confidence="low",
                   criteria={k: None for k in ("opening", "interaction", "warmth", "closing", "presence")},
                   signal_scores={n: None for n in SIGNAL_NAMES})
    html = render_html(a, {n: Signal(n, None) for n in SIGNAL_NAMES}, cal(), [], [], 60, ["No speech was found in the audio."])
    assert "Not rated" in html and "Score n/a" in html
