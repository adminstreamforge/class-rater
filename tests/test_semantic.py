import numpy as np

from rater.semantic import SemanticMatcher
from rater.types import Segment

VOCAB = ["school", "day", "homework", "puzzle", "knight", "name"]


def fake_embed(texts):
    return np.array([[t.lower().count(w) + 1e-3 for w in VOCAB] for t in texts], dtype=np.float32)


def test_match_indices_by_similarity():
    m = SemanticMatcher(fake_embed, {"rapport": ["how is school"], "homework": ["homework puzzle"]}, threshold=0.9)
    segs = [Segment(0, 2, "Tell me about your school", "teacher"), Segment(3, 5, "The knight jumps", "teacher"),
            Segment(6, 8, "school school", "child")]
    assert m.match_indices(segs, "rapport") == {0}
    assert m.match_indices(segs, "homework") == set()


def test_per_kind_thresholds():
    """bge-small scores true homework phrasings ~0.74 but true rapport ~0.85+, so each kind gets its own cut."""
    m = SemanticMatcher(fake_embed, {"rapport": ["school name"], "homework": ["homework puzzle"]},
                        threshold={"rapport": 0.99, "homework": 0.6})
    segs = [Segment(0, 2, "your school please", "teacher"), Segment(3, 5, "homework is due", "teacher")]
    assert m.match_indices(segs, "rapport") == set()          # cos 0.71 < 0.99
    assert m.match_indices(segs, "homework") == {1}           # cos 0.71 >= 0.6
