from rater.asr import plan_windows, split_on_pauses


def test_plan_windows_short_class_is_full():
    assert plan_windows(1800, budget_s=3600) == [(0.0, 1800)]


def test_plan_windows_long_class_stays_in_budget():
    w = plan_windows(5400, budget_s=2400)
    total = sum(b - a for a, b in w)
    assert total <= 2400 + 1e-6
    assert w[0][0] == 0.0 and w[-1][1] == 5400          # opening and closing always covered
    assert all(a < b for a, b in w)
    assert all(w[i][1] <= w[i + 1][0] for i in range(len(w) - 1))  # no overlaps, in order


def test_plan_windows_tiny_budget_keeps_head_and_tail():
    w = plan_windows(3600, budget_s=600)
    assert w[0][0] == 0.0 and w[-1][1] == 3600 and sum(b - a for a, b in w) <= 600 + 1e-6


def test_split_on_pauses_separates_reply():
    words = [(0.0, 0.3, " Arjun,"), (0.35, 0.6, " where"), (0.65, 0.9, " can"), (0.95, 1.2, " it"), (1.25, 1.5, " go?"),
             (2.1, 2.4, " F3"), (2.45, 2.7, " ma'am.")]
    segs = split_on_pauses(words)
    assert [s.text for s in segs] == ["Arjun, where can it go?", "F3 ma'am."]
    assert segs[1].start == 2.1 and segs[1].end == 2.7


class _Info:
    language, language_probability = "en", 0.99


class _FakeWhisper:
    def __init__(self): self.calls = []
    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        return iter([]), _Info()


def test_transcriber_does_not_use_hotwords():
    """hotwords fixed 'knight' on the TTS mock but, on 10 min of real class audio, made Whisper base 3.2x slower,
    dropped 29% of the words and forced temperature fallbacks up to 1.0. The mishearing is handled in textsig."""
    import numpy as np
    from rater.asr import Transcriber
    t = Transcriber.__new__(Transcriber)
    t.model = _FakeWhisper()
    t.transcribe(np.zeros(16000 * 30, np.float32), budget_s=3600)
    decode_calls = [c for c in t.model.calls if c.get("word_timestamps")]
    assert decode_calls and all("hotwords" not in c and "initial_prompt" not in c for c in decode_calls)


class _SeqInfo:
    def __init__(self, lang, p): self.language, self.language_probability = lang, p


class _VotingWhisper:
    """Language detection answers in turn; decode calls (word_timestamps=True) return nothing."""
    def __init__(self, answers): self.answers, self.calls = list(answers), []
    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        if kw.get("language") is None:
            return iter([]), _SeqInfo(*self.answers.pop(0))
        return iter([]), _SeqInfo(kw["language"], 1.0)


def test_language_is_a_vote_across_the_class_not_the_opening():
    """An English class with Malayalam small talk early on was detected as 'ml' (p=0.84) from its first minutes;
    windows spread across the class voted English 4/5."""
    import numpy as np
    from rater.asr import Transcriber
    t = Transcriber.__new__(Transcriber)
    t.model = _VotingWhisper([("ml", 0.98), ("en", 0.99), ("en", 0.99), ("en", 0.83), ("en", 0.58)])
    tr = t.transcribe(np.zeros(16000 * 1800, np.float32), budget_s=3600)
    assert tr.language == "en" and not tr.translated
    assert all(c.get("task") == "transcribe" for c in t.model.calls if c.get("word_timestamps"))


def test_mostly_malayalam_class_is_translated():
    import numpy as np
    from rater.asr import Transcriber
    t = Transcriber.__new__(Transcriber)
    t.model = _VotingWhisper([("en", 0.58), ("ml", 0.99), ("ml", 0.96), ("ml", 0.97), ("ml", 0.86)])
    tr = t.transcribe(np.zeros(16000 * 1800, np.float32), budget_s=3600)
    assert tr.language == "ml" and tr.translated


def test_mixed_language_is_detected_without_translating():
    import numpy as np
    from rater.asr import Transcriber
    t = Transcriber.__new__(Transcriber)
    t.model = _VotingWhisper([("ml", 0.6), ("ml", 0.6), ("ml", 0.6), ("en", 0.99), ("en", 0.99)])
    tr = t.transcribe(np.zeros(16000 * 1800, np.float32), budget_s=3600)
    assert tr.language == "en" and not tr.translated and tr.mixed_language


class _W:
    def __init__(self, s, e, word): self.start, self.end, self.word = s, e, word


class _S:
    def __init__(self):
        self.start, self.end, self.text, self.words = 1.0, 1.5, " hi", [_W(1.0, 1.5, " hi")]


class _PieceWhisper:
    def __init__(self): self.lengths = []
    def transcribe(self, audio, **kw):
        if kw.get("word_timestamps"):
            self.lengths.append(len(audio) / 16000)
            return iter([_S()]), _Info()
        return iter([]), _Info()


def test_long_class_is_transcribed_in_pieces_to_bound_memory():
    """Regression: a 45-minute class decoded in one call peaked at 3.5 GB (Whisper's features for the whole class)
    and the free host (2.7 GB) killed the app. Pieces of about 5 minutes keep the peak low; timestamps stay absolute."""
    import numpy as np
    from rater.asr import Transcriber
    t = Transcriber.__new__(Transcriber)
    t.model = _PieceWhisper()
    tr = t.transcribe(np.zeros(16000 * 1000, np.float32), budget_s=5300)
    assert tr.mode == "full" and len(t.model.lengths) >= 4
    assert max(t.model.lengths) <= 320 and abs(sum(t.model.lengths) - 1000) < 1
    starts = [s.start for s in tr.segments]
    assert starts[0] == 1.0 and all(b - a >= 200 for a, b in zip(starts, starts[1:]))


def test_pieces_are_cut_at_a_quiet_moment():
    import numpy as np
    from rater.asr import piece_bounds
    rng = np.random.default_rng(0)
    audio = (0.3 * rng.standard_normal(16000 * 700)).astype(np.float32)
    audio[16000 * 293: 16000 * 294] = 0.0                     # a pause 7 s before the nominal 300 s cut
    b = piece_bounds(audio, 0.0, 700.0, max_s=300.0, search_s=10.0)
    assert b[0][0] == 0.0 and b[-1][1] == 700.0 and all(x[1] == y[0] for x, y in zip(b, b[1:]))
    assert 293.0 <= b[0][1] <= 294.0
