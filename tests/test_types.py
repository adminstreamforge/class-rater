from rater.types import Segment, Transcript, fmt_ts


def test_segment_duration_never_negative():
    assert Segment(5.0, 3.0, "x").duration == 0.0
    assert Segment(1.0, 3.5, "x").duration == 2.5


def test_transcript_covered_seconds():
    t = Transcript("en", 0.99, False, "windows", [(0, 60), (100, 160)], [])
    assert t.covered_s == 120


def test_fmt_ts():
    assert fmt_ts(None) == ""
    assert fmt_ts(65.4) == "01:05"
    assert fmt_ts(3725) == "1:02:05"
