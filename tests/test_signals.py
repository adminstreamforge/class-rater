import numpy as np

from rater.signals import SIGNAL_NAMES, compute_signals, turns
from rater.types import FrameInfo, Segment, Transcript


def seg(t, d, text, role):
    return Segment(t, t + d, text, role)


def class_transcript():
    s = [seg(5, 3, "Hello everyone, good evening!", "teacher"), seg(9, 1, "Hello ma'am", "child"),
         seg(11, 3, "Riya, how was your day?", "teacher"), seg(15, 2, "Good ma'am", "child"),
         seg(18, 3, "Very good Riya. Arjun, introduce yourself?", "teacher"), seg(22, 2, "I am Arjun", "child"),
         seg(25, 3, "Welcome Arjun! Yes Arjun.", "teacher"),
         seg(400, 4, "The knight moves in an L shape on the board.", "teacher"),
         seg(405, 4, "The bishop moves diagonally, check!", "teacher"),
         seg(410, 3, "Riya, where can the knight go?", "teacher"), seg(414, 1, "F3", "child"),
         seg(420, 2, "Well done!", "teacher"),
         seg(1700, 3, "Today we learned the knight fork.", "teacher"),
         seg(1720, 4, "For homework solve the five puzzles before the next class.", "teacher"),
         seg(1790, 2, "Bye bye, see you in the next class!", "teacher"), seg(1793, 1, "Bye ma'am", "child")]
    return Transcript("en", 0.99, False, "full", [(0, 1800)], s)


def frames():
    return [FrameInfo(t, "speaker" if t < 60 else "share", t < 60, t >= 60, 150.0, 40.0) for t in range(0, 1800, 6)]


def test_turns_merge_same_role():
    out = turns([seg(0, 1, "a", "teacher"), seg(1.5, 1, "b", "teacher"), seg(3, 1, "c", "child")])
    assert [(t.role, t.text) for t in out] == [("teacher", "a b"), ("child", "c")]


def test_compute_signals_full_class():
    audio = (0.1 * np.sin(2 * np.pi * 200 * np.arange(16000 * 1800) / 16000)).astype(np.float32)
    sig = compute_signals(class_transcript(), frames(), audio)
    assert tuple(sig) == SIGNAL_NAMES
    v = {k: s.value for k, s in sig.items()}
    assert v["open_greeting"] >= 1 and v["open_child_turns"] == 3 and v["open_rapport"] >= 2
    assert abs(v["lesson_start_min"] - (400 - 5) / 60) < 0.01
    assert v["names_addressed"] == 2 and v["homework"] == 1 and v["close_recap"] == 1 and v["close_goodbye"] >= 1
    assert v["answered_q_rate"] == 1.0             # all 3 teacher questions got a child's reply within 8 s
    assert v["teacher_face_pct"] == 1.0 and v["camera_off_pct"] == 0.0
    assert 0 < v["child_talk_share"] < 0.5 and v["dead_air_pct"] > 0.5
    assert sig["homework"].evidence[0].t == 1720


def test_compute_signals_without_speech_or_frames():
    empty = Transcript("en", 0.0, False, "full", [(0, 600)], [])
    sig = compute_signals(empty, [], np.zeros(16000 * 600, np.float32))
    assert sig["turn_switches_pm"].value is None and sig["teacher_face_pct"].value is None
    assert sig["homework"].value is None and sig["audio_clip_pct"].value == 0.0


class _MatchEverything:
    def match_indices(self, segments, kind, roles=("teacher",), t_from=None, t_to=None):
        return {i for i, s in enumerate(segments) if s.role in roles}


def test_homework_is_phrase_only_even_with_a_semantic_matcher():
    """bge-small scored 'Now let us solve a puzzle' (in class) 0.76 vs a real homework line 0.74, so meaning-based
    matching cannot tell homework from classwork: only the phrase list counts."""
    audio = np.zeros(16000 * 1800, np.float32)
    sig = compute_signals(class_transcript(), frames(), audio, semantic=_MatchEverything())
    assert sig["homework"].value == 1


def test_homework_counts_only_when_set_near_the_end():
    """Asking about last week's homework at the start is not giving homework (sample average-2: 6 mentions, all
    in the first 6 minutes; rater: 'should give HWs')."""
    segs = [seg(60, 3, "Did you complete the homework?", "teacher"), seg(65, 2, "Yes ma'am", "child"),
            seg(400, 4, "The knight moves in an L shape on the board.", "teacher"),
            seg(1790, 2, "Bye everyone!", "teacher")]
    tr = Transcript("en", 0.99, False, "full", [(0, 1800)], segs)
    sig = compute_signals(tr, frames(), np.zeros(16000 * 1800, np.float32))
    assert sig["homework"].value == 0


def test_goodbye_and_greeting_count_whoever_says_them():
    """The voice split is approximate; a goodbye exchange counts even if the teacher's 'bye' was heard as a child."""
    segs = [seg(5, 2, "Hello ma'am!", "child"), seg(400, 4, "The knight moves in an L shape on the board.", "teacher"),
            seg(1790, 2, "Bye ma'am, good night!", "child"), seg(1795, 1, "Bye!", "unknown")]
    tr = Transcript("en", 0.99, False, "full", [(0, 1800)], segs)
    sig = compute_signals(tr, frames(), np.zeros(16000 * 1800, np.float32))
    assert sig["close_goodbye"].value == 2 and sig["open_greeting"].value == 1


def test_evidence_does_not_repeat_its_own_timestamp():
    fr = [FrameInfo(t, "camera_off" if t in (30, 600, 606, 612) else "share", False, False) for t in range(0, 1800, 6)]
    sig = compute_signals(class_transcript(), fr, np.zeros(16000 * 1800, np.float32))
    texts = [e.text for e in sig["camera_off_pct"].evidence] + [e.text for e in sig["dead_air_pct"].evidence]
    assert "camera-off until 10:12" in texts and "camera-off" in texts
    assert all("from" not in t for t in texts) and any(t.endswith("s of silence") for t in texts)


def test_audio_without_speech_counts_as_dead_air_and_no_audio_is_unmeasured():
    empty = Transcript("en", 0.0, False, "full", [(0, 600)], [])
    assert compute_signals(empty, [], np.zeros(16000 * 600, np.float32))["dead_air_pct"].value == 1.0
    no_audio = compute_signals(empty, [], np.zeros(0, np.float32))
    assert no_audio["dead_air_pct"].value is None and no_audio["audio_clip_pct"].value is None
