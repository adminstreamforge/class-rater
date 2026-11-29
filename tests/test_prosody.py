import numpy as np

from rater.prosody import clip_fraction, loudness_var_db, pitch_var_st
from rater.types import Segment

SR = 16000


def tone(freqs, seconds_each=1.0, amp=0.3):
    t = np.arange(int(SR * seconds_each)) / SR
    return np.concatenate([amp * np.sin(2 * np.pi * f * t) for f in freqs]).astype(np.float32)


def test_pitch_variation_higher_for_lively_voice():
    flat = tone([200] * 6); lively = tone([150, 260, 180, 300, 160, 240])
    seg = [Segment(0, 6, "x", "teacher")]
    assert pitch_var_st(lively, seg) > pitch_var_st(flat, seg) + 2


def test_loudness_variation():
    a = np.concatenate([tone([200], 2, 0.05), tone([200], 2, 0.5)])
    segs = [Segment(0, 2, "a", "teacher"), Segment(2, 4, "b", "teacher")]
    assert loudness_var_db(a, segs) > 5


def test_clip_fraction():
    a = np.zeros(1000, np.float32); a[:10] = 1.0
    assert clip_fraction(a) == 0.01
