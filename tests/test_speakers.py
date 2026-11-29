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


def test_video_narration_in_short_pieces_is_media_but_chatty_children_are_not():
    """A played video's narration is one voice speaking in long unbroken runs, even when Whisper cuts it into
    2-second pieces (sample good-1: run p90 79 s). Children reply between teacher turns (run p90 <= 9 s)."""
    segs, emb = [], {}
    t = 0.0
    for k in range(40):                                  # teacher and children alternate for ~10 minutes
        segs.append(Segment(t, t + 3, "teacher")); emb[len(segs) - 1] = _vec(0); t += 4
        segs.append(Segment(t, t + 2, "child")); emb[len(segs) - 1] = _vec(1); t += 3
    for k in range(60):                                  # then a 2-minute video: 60 narration pieces of 2 s
        segs.append(Segment(t, t + 2, "video")); emb[len(segs) - 1] = _vec(2); t += 2.2
    for k in range(10):
        segs.append(Segment(t, t + 3, "teacher")); emb[len(segs) - 1] = _vec(0); t += 4
    assign_roles(segs, emb)
    roles = {s.text: {x.role for x in segs if x.text == s.text} for s in segs}
    assert roles["video"] == {"media"} and roles["child"] == {"child"} and roles["teacher"] == {"teacher"}


def test_children_inside_the_teacher_cluster_are_split_off_per_class():
    """In chatty classes children's short replies were absorbed into the teacher's voice cluster (cos ~0.65 to the
    teacher). A cut-off chosen per class from the similarity distribution separates them."""
    segs, emb = [], {}
    for i in range(40):
        segs.append(Segment(i * 10, i * 10 + 3, "t")); emb[len(segs) - 1] = _mix(1.0, 0.0, noise=0.01)
    for i in range(20):
        segs.append(Segment(i * 10 + 4, i * 10 + 5, "c")); emb[len(segs) - 1] = _mix(0.65, 0.76, noise=0.01)
    assign_roles(segs, emb, cluster_threshold=0.4)
    assert [s.role for s in segs[40:]] == ["child"] * 20 and [s.role for s in segs[:40]] == ["teacher"] * 40


def test_single_voice_class_is_not_split_in_half():
    segs, emb = [], {}
    for i in range(30):
        segs.append(Segment(i * 10, i * 10 + 3, "t")); emb[len(segs) - 1] = _mix(1.0, 0.0, noise=0.03)
    assign_roles(segs, emb)
    assert {s.role for s in segs} == {"teacher"}


def test_embedding_reports_progress_so_the_page_stays_connected():
    """Regression: on the host, a real 45-minute class's voice split ran for minutes without a progress update and
    the browser session was reset before the report arrived."""
    import numpy as np
    from rater.speakers import embed_segments
    from rater.types import Segment

    class _E:
        def embed(self, chunk): return np.ones(4, np.float32)
    segs = [Segment(i * 2.0, i * 2.0 + 1.5, "x") for i in range(100)]
    ticks = []
    out = embed_segments(np.zeros(16000 * 210, np.float32), segs, _E(), on_progress=ticks.append)
    assert len(out) == 100 and len(ticks) >= 4 and ticks == sorted(ticks) and 0 < ticks[-1] <= 1.0
