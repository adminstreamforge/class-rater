import numpy as np

from rater.pipeline import Analysis, Config, analyse, reliability_flags
from rater.types import FrameInfo, ProbeInfo, Segment, Transcript


class FakeTranscriber:
    def __init__(self, lang="en"): self.lang = lang
    def transcribe(self, audio, budget_s, on_progress=None):
        segs = [Segment(1, 4, "Hello everyone, how are you?"), Segment(5, 6, "Fine ma'am"),
                Segment(7, 10, "The knight moves, check the board, pawn!")]
        return Transcript(self.lang, 0.95, self.lang != "en", "full", [(0, len(audio) / 16000)], segs)


class FakeEmbedder:
    def embed(self, samples): return np.ones(8, np.float32)


class FakeFaces:
    def detect(self, bgr): return []


class FakeModels:
    def __init__(self, lang="en"):
        self.transcriber, self.embedder, self.faces, self.semantic = FakeTranscriber(lang), FakeEmbedder(), FakeFaces(), None


def test_analyse_runs_end_to_end(synth_video, tmp_path):
    a = analyse(synth_video, tmp_path, FakeModels(), Config(), lambda f, m: None)
    assert isinstance(a, Analysis) and a.probe.has_audio and len(a.frames) >= 3
    assert set(a.signals) and a.timings["asr"] >= 0


def test_analyse_without_audio(silent_video, tmp_path):
    a = analyse(silent_video, tmp_path, FakeModels(), Config(), lambda f, m: None)
    assert a.transcript.segments == [] and any("no audio" in f.lower() for f in a.flags)
    assert a.signals["teacher_face_pct"].value is not None or a.frames == []


def test_flags_non_english():
    p = ProbeInfo(3600, 1920, 1080, 25, True)
    t = Transcript("ml", 0.9, True, "windows", [(0, 600), (3000, 3600)], [Segment(0, 1, "x")])
    flags = reliability_flags(p, t, [FrameInfo(0, "share", False, False)] * 30, n_embedded=50)
    assert any("translated" in f for f in flags) and any("Transcribed 20 of 60 minutes" in f for f in flags)


def test_default_config_matches_benchmark_and_rulings():
    c = Config()
    assert c.whisper_model == "base" and c.asr_budget_s == 5300
    assert c.semantic_threshold == {"rapport": 0.78}
    assert c.cluster_threshold == 0.5 and c.min_gap == 0.15 and not hasattr(c, "teacher_sim")


def test_flags_mixed_language_and_possible_one_to_one():
    p = ProbeInfo(3600, 1920, 1080, 25, True)
    t = Transcript("en", 0.52, False, "full", [(0, 3600)], [Segment(0, 10, "x", "teacher"), Segment(11, 40, "y", "child")])
    t.mixed_language = True
    flags = reliability_flags(p, t, [FrameInfo(0, "share", False, False)] * 30, n_embedded=50)
    assert any("not be English" in f for f in flags)
    assert any("one-to-one" in f for f in flags)                 # the 'teacher' speaks less than the 'child'
