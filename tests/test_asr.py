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
