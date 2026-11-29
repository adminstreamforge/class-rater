import math

from rater.rubric import (CRITERIA, assess, calibrate, confidence, isotonic, leave_one_out, overall, rate,
                          signal_score)
from rater.signals import SIGNAL_NAMES


def test_criteria_cover_every_signal_once_and_weights_sum_to_one():
    names = [n for _, _, sigs in CRITERIA.values() for n in sigs]
    assert sorted(names) == sorted(SIGNAL_NAMES)
    assert abs(sum(w for _, w, _ in CRITERIA.values()) - 1.0) < 1e-9


def test_isotonic_pools_violations():
    assert isotonic([1, 3, 2, 4]) == [1, 2.5, 2.5, 4]


def test_signal_score_curve():
    a = [1.0, 2.0, 3.0, 4.0]
    assert signal_score(1.0, a) == 0.5 and signal_score(4.0, a) == 3.5
    assert signal_score(2.5, a) == 2.0
    assert signal_score(-100, a) == 0.0 and signal_score(100, a) == 4.0


def make_samples():
    """Signal 'praise_pm' tracks the label; 'teacher_wpm' is noise; 'camera_off_pct' is lower-is-better."""
    rows = {"Poor": [(0.1, 150, 0.30), (0.2, 170, 0.25), (0.15, 160, 0.4), (0.12, 140, 0.35)],
            "Average": [(0.3, 135, 0.2), (0.35, 175, 0.15)], "Good": [(0.6, 165, 0.1), (0.7, 145, 0.08)],
            "Excellent": [(1.0, 155, 0.02), (1.2, 172, 0.0)]}
    out = {}
    for label, rs in rows.items():
        for k, (p, w, c) in enumerate(rs, 1):
            vals = {n: None for n in SIGNAL_NAMES}
            vals.update(praise_pm=p, teacher_wpm=w, camera_off_pct=c)
            out[f"{label.lower()}-{k}"] = {"label": label, "values": vals}
    return out


def test_calibrate_selects_informative_signals_only():
    cal = calibrate(make_samples())
    assert cal["signals"]["praise_pm"]["scored"] and cal["signals"]["camera_off_pct"]["scored"]
    assert not cal["signals"]["teacher_wpm"]["scored"]
    assert not cal["signals"]["homework"]["scored"]            # no data at all
    assert cal["cuts"] == sorted(cal["cuts"])


def test_overall_renormalises_missing_criteria():
    cal = calibrate(make_samples())
    vals = {n: None for n in SIGNAL_NAMES}; vals["praise_pm"] = 1.1
    total, crit, _ = overall(vals, cal)
    assert crit["warmth"] is not None and crit["opening"] is None and math.isclose(total, crit["warmth"])
    assert math.isnan(overall({n: None for n in SIGNAL_NAMES}, cal)[0])


def test_rate_and_confidence():
    cuts = [1.5, 2.25, 3.0]
    assert [rate(s, cuts) for s in (0.4, 1.8, 2.6, 3.5)] == ["Poor", "Average", "Good", "Excellent"]
    assert confidence(3.6, cuts, []) == "high"
    assert confidence(3.1, cuts, []) == "low"
    assert confidence(2.6, cuts, ["non-English"]) == "medium"
    assert confidence(float("nan"), cuts, []) == "low"


def test_leave_one_out_and_assess():
    s = make_samples()
    rows = leave_one_out(s)
    assert len(rows) == len(s) and {r["id"] for r in rows} == set(s)
    acc = sum(r["pred"] == r["label"] for r in rows) / len(rows)
    assert acc >= 0.5
    a = assess(s["excellent-1"]["values"], calibrate(s), [])
    assert a.rating == "Excellent" and a.criteria["warmth"] is not None


def test_weights_follow_rater_note_counts():
    """Weights = share of the 10 rater notes that raise each criterion: opening 6, interaction 7, warmth 5,
    closing & homework 7, presence 5 (backdrop-only mentions excluded: present in almost every class)."""
    counts = {"opening": 6, "interaction": 7, "warmth": 5, "closing": 7, "presence": 5}
    for key, (_, w, _) in CRITERIA.items():
        assert abs(w - counts[key] / 30) < 1e-9


def test_tied_anchors_do_not_create_cliffs():
    """Isotonic ties made 6 goodbye phrases score 1.5 and 7 score 4.0; tied anchors must share one point."""
    a = [1.0, 2.0, 2.0, 3.0]
    assert abs(signal_score(2.0, a) - 2.0) < 1e-6
    assert abs(signal_score(2.001, a) - signal_score(1.999, a)) < 0.01


def test_nothing_measurable_is_not_rated_and_little_evidence_is_low_confidence():
    cal = calibrate(make_samples())
    none = assess({n: None for n in SIGNAL_NAMES}, cal, [])
    assert none.rating == "Not rated" and none.confidence == "low"
    one = {n: None for n in SIGNAL_NAMES}; one["camera_off_pct"] = 0.0      # only presence (17% of weight) measurable
    assert assess(one, cal, []).confidence == "low"
