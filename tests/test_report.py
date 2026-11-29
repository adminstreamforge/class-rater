import re

from rater.report import RATING_COLOR, Finding, bullets, headline, render_html, timeline_svg, tips, to_json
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
    assert b[0].kind == "strength" and ("00:41", "“Hello everyone!”") in b[0].evidence
    hw = bullets("closing", signals(), assessment(), cal())
    assert any(x.kind == "gap" and "No homework" in x.text for x in hw)


def test_report_says_not_enough_evidence():
    b = bullets("presence", {n: Signal(n, None) for n in SIGNAL_NAMES}, assessment(), cal())
    assert b == [Finding("neutral", "Not enough evidence in this recording to judge this.", [])]


def test_counts_use_proper_plurals():
    one = bullets("closing", signals(homework=1.0), assessment(signal_scores={n: 2.0 for n in SIGNAL_NAMES}), cal())
    assert any(x.text == "1 homework mention" for x in one)
    s = signals() | {"open_greeting": Signal("open_greeting", 3.0)}
    assert any(x.text == "3 greetings in the first 6 minutes" for x in bullets("opening", s, assessment(), cal()))


def test_report_has_no_emoji_or_long_dashes():
    html = render_html(assessment(), signals(1.0), cal(), [Segment(0, 30, "a", "teacher")], [], 120, ["n"])
    for bad in ("✅", "⚠️", "—", "–", "♟"):
        assert bad not in html, bad


def test_verdict_scale_marks_the_score_on_the_real_cut_points():
    html = render_html(assessment(), signals(1.0), cal(), [], [], 120, [])
    assert 'aria-label="Score 2.6 of 4, in the Good band"' in html
    assert "left:65.0%" in html                         # 2.6 / 4
    assert "width:37.5%" in html and "width:18.8%" in html   # Poor 0-1.5, Average 1.5-2.25


def test_criterion_bar_takes_the_colour_of_its_own_band():
    """An Excellent class with a weak opening must not paint the opening green."""
    html = render_html(assessment(rating="Excellent"), signals(1.0), cal(), [], [], 120, [])
    def bar(key):
        block = html.split(f'data-criterion="{key}"')[1].split("data-criterion=")[0]
        return re.search(r'class="cr-fill" style="width:[\d.]+%;background:(#[0-9a-f]{6})', block).group(1)
    assert bar("opening") == RATING_COLOR["Excellent"] and bar("closing") == RATING_COLOR["Poor"]


def test_reliability_notes_come_before_the_criteria():
    html = render_html(assessment(), signals(1.0), cal(), [], [], 120, ["Transcribed 2 of 2 minutes."])
    assert html.index("Transcribed 2 of 2 minutes.") < html.index('data-criterion="opening"')


def test_signal_table_uses_plain_labels_and_units():
    html = render_html(assessment(), signals(1.0), cal(), [], [], 120, [])
    table = html.split("<table")[1]
    assert "Homework mentions" in table and ">open_greeting<" not in table
    assert "100%" in table                              # child_talk_share 1.0 shown as a percentage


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


def test_timeline_survives_streamlits_html_sanitiser():
    """st.html runs DOMPurify with the HTML-only profile, which deletes inline <svg>; an <img> data URI survives."""
    import base64
    html = render_html(assessment(), signals(1.0), cal(), [Segment(0, 30, "a", "teacher")], [], 120, [])
    assert "<svg" not in html
    uri = re.search(r'<img class="cr-timeline" src="data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)"', html).group(1)
    svg = base64.b64decode(uri).decode()
    assert svg.startswith("<svg") and "currentColor" not in svg     # an <img> SVG cannot inherit the page colour


def test_tips_come_from_different_criteria():
    """Two tips about rapport (lesson start + open_rapport) read as repetition; one tip per criterion."""
    a = assessment(signal_scores={n: 3.0 for n in SIGNAL_NAMES} | {"lesson_start_min": 0.2, "open_rapport": 0.3,
                                                                    "praise_pm": 0.5, "homework": 0.9})
    t = tips(a, signals())
    assert len(t) == 3 and sum("rapport" in x.lower() for x in t) == 1 and "homework" in t[2].lower()


def test_close_marker_labels_are_staggered_not_overlapping():
    svg = timeline_svg([Segment(0, 30, "a", "teacher")], [], 90, {"homework": 76, "goodbye": 78})
    ys = {re.search(rf'y="(\d+)"[^>]*>{w}<', svg).group(1) for w in ("homework", "goodbye")}
    assert len(ys) == 2


def test_minute_ticks_suit_the_class_length():
    assert ">1 min<" in timeline_svg([], [], 120, {})
    long = timeline_svg([], [], 45 * 60, {})
    assert ">40 min<" in long and ">5 min<" not in long


def test_marker_near_right_edge_is_right_aligned():
    svg = timeline_svg([Segment(0, 30, "a", "teacher")], [], 600, {"goodbye": 590})
    assert 'text-anchor="end"' in svg and ">goodbye<" in svg


def test_homework_zero_wording_matches_what_is_measured():
    b = bullets("closing", signals(), assessment(), cal())
    assert any("No homework set at the end of the class" in x.text for x in b)


def test_not_rated_report_renders():
    a = assessment(rating="Not rated", score=float("nan"), confidence="low",
                   criteria={k: None for k in ("opening", "interaction", "warmth", "closing", "presence")},
                   signal_scores={n: None for n in SIGNAL_NAMES})
    html = render_html(a, {n: Signal(n, None) for n in SIGNAL_NAMES}, cal(), [], [], 60, ["No speech was found in the audio."])
    assert "Not rated" in html and ">n/a<" in html and 'class="cr-scale"' not in html
