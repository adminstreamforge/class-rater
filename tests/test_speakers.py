import numpy as np

from rater.speakers import assign_roles
from rater.types import Segment

rng = np.random.default_rng(0)


def _vec(axis: int, noise: float = 0.05) -> np.ndarray:
    v = np.zeros(16); v[axis] = 1.0
    return v + rng.normal(0, noise, 16)


def test_dominant_voice_is_teacher_others_children():
    segs, emb = [], {}
    for i in range(30):                       # teacher: many 3 s segments on axis 0
        segs.append(Segment(i * 10, i * 10 + 3, "t")); emb[len(segs) - 1] = _vec(0)
    for i in range(10):                       # children: short segments on axes 1-3
        segs.append(Segment(i * 10 + 4, i * 10 + 4.8, "c")); emb[len(segs) - 1] = _vec(1 + i % 3)
    assign_roles(segs, emb)
    assert [s.role for s in segs[:30]] == ["teacher"] * 30
    assert [s.role for s in segs[30:]] == ["child"] * 10


def test_long_non_teacher_cluster_is_media():
    segs, emb = [], {}
    for i in range(30):
        segs.append(Segment(i * 20, i * 20 + 4, "t")); emb[len(segs) - 1] = _vec(0)
    for i in range(12):                       # a narrated video: long segments, one other voice
        segs.append(Segment(1000 + i * 8, 1000 + i * 8 + 7, "v")); emb[len(segs) - 1] = _vec(5)
    assign_roles(segs, emb)
    assert {s.role for s in segs[30:]} == {"media"}


def test_unembedded_segments_are_unknown_and_too_few_means_all_unknown():
    segs = [Segment(0, 0.3, "ok"), Segment(1, 4, "a"), Segment(5, 8, "b")]
    assign_roles(segs, {1: _vec(0), 2: _vec(0)})
    assert [s.role for s in segs] == ["unknown"] * 3


def _mix(w0: float, w1: float, noise: float = 0.03) -> np.ndarray:
    v = np.zeros(16); v[0], v[1] = w0, w1
    return v + rng.normal(0, noise, 16)


def test_similar_voices_still_split_with_default_thresholds():
    """Real voice embeddings are not orthogonal: on the mock class two different voices had cosine ≈ 0.5."""
    segs, emb = [], {}
    for i in range(30):
        segs.append(Segment(i * 10, i * 10 + 3, "t")); emb[len(segs) - 1] = _mix(1.0, 0.0)
    for i in range(10):                       # cos(teacher, child) ≈ 0.5
        segs.append(Segment(i * 10 + 4, i * 10 + 5, "c")); emb[len(segs) - 1] = _mix(0.5, 0.866)
    assign_roles(segs, emb)
    assert [s.role for s in segs[30:]] == ["child"] * 10
    assert [s.role for s in segs[:30]] == ["teacher"] * 30
