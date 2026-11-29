from rater.textsig import hits, lesson_start_min, names_addressed
from rater.types import Segment

T = "teacher"


def S(t, text, role=T):
    return Segment(t, t + 2, text, role)


def test_hits_respects_role_and_window():
    segs = [S(10, "Hello everyone!"), S(20, "hello ma'am", "child"), S(500, "Hi again")]
    found = hits(segs, "greeting", t_from=0, t_to=360)
    assert [i for i, _ in found] == [0]
    assert found[0][1].t == 10 and "Hello everyone" in found[0][1].text


def test_hits_extra_indices_from_semantic_matches():
    segs = [S(5, "Tell me something about your school today")]
    assert hits(segs, "rapport") == []
    assert [i for i, _ in hits(segs, "rapport", extra={0})] == [0]


def test_praise_ignores_plain_good():
    segs = [S(1, "good"), S(2, "Very good, Riya!"), S(3, "okay good")]
    assert [i for i, _ in hits(segs, "praise")] == [1]


def test_names_addressed_counts_distinct_repeated_vocatives():
    segs = [S(1, "Riya, can you tell me?"), S(5, "Very good Riya."), S(9, "Arjun, your turn."),
            S(12, "Yes Arjun!"), S(15, "Okay, now look."), S(18, "Kabir, once?")]
    n, ev = names_addressed(segs)
    assert n == 2                                    # Kabir only once -> not counted; Okay is stoplisted
    assert {e.text.split()[0].strip(",.!?") for e in ev} >= {"Riya", "Arjun"}


def test_names_addressed_merges_misspellings():
    segs = [S(1, "Kavish, go."), S(3, "Yes Kavish."), S(5, "Kaavish, again?"), S(7, "Good Kaavish.")]
    assert names_addressed(segs)[0] == 1


def test_lesson_start_detects_first_dense_chess_talk():
    segs = [S(0, "Hello, how was your day?"), S(60, "Did you eat?"),
            S(200, "The knight moves in an L shape on the board."), S(230, "The bishop moves diagonally. Check!")]
    v, ev = lesson_start_min(segs, t0=0)
    assert abs(v - 200 / 60) < 0.01 and ev[0].t == 200


def test_lesson_start_none_without_chess():
    assert lesson_start_min([S(0, "Hello")], t0=0)[0] is None


def test_phrase_lists_are_all_strings():
    """YAML 1.1 reads bare yes/no as booleans; that once broke the name stoplist."""
    from rater.textsig import PHRASES
    bad = [(k, w) for k, v in PHRASES.items() if isinstance(v, list) for w in v if not isinstance(w, str)]
    assert bad == []


def test_lesson_start_counts_misheard_knight():
    """Whisper base often writes 'knight' as 'night'; in a chess class that is the piece, not the time of day."""
    segs = [S(0, "Hello everyone"), S(120, "The night jumps over."), S(125, "Can the night go there?"),
            S(130, "Yes, the night and the queen.")]
    v, _ = lesson_start_min(segs, t0=0)
    assert v is not None and abs(v - 2.0) < 0.01


def test_greetings_are_not_names():
    """re.I on the vocative pattern let 'Good evening' capture 'evening' as a child's name (sample excellent-1)."""
    segs = [S(1, "Good evening, man."), S(3, "Good evening everyone."), S(5, "Good evening, Riya!"), S(7, "Very good Riya.")]
    n, ev = names_addressed(segs)
    assert n == 1 and ev[0].text.startswith("Riya")


def test_lesson_start_ignores_good_night_and_let_me_check():
    """'Good night.' and 'let me check' are not chess talk (sample excellent-1 and weak-1)."""
    segs = [S(0, "Good night. Good night everyone."), S(10, "Good night!"), S(20, "Okay let me check."),
            S(25, "Let me check again, check it.")]
    assert lesson_start_min(segs, t0=0)[0] is None


def test_good_night_does_not_make_a_chess_window():
    segs = [S(0, "Good night, good night."), S(10, "Good night, the queen is here.")]
    assert lesson_start_min(segs, t0=0)[0] is None      # only 'queen' is chess here
