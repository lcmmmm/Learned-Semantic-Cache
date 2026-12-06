"""threshold_at_precision with a minimum number of accepted pairs."""
import numpy as np
import pytest

from semcache.metrics import threshold_at_precision


def test_default_behaviour_unchanged():
    y = [1, 1, 0, 1, 0]
    s = [0.9, 0.8, 0.7, 0.6, 0.5]
    # precision by cut: 1, 1, 2/3, 3/4, 3/5 -> lowest t with P >= 0.75 is 0.6
    assert threshold_at_precision(y, s, 0.75) == pytest.approx(0.6)


def test_small_top_bucket_is_ignored():
    # 7 perfect pairs at the top, then precision 0.9 for the next 200.
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(7), (rng.random(200) < 0.9)].astype(int)
    s = np.r_[np.linspace(1.0, 0.99, 7), np.linspace(0.98, 0.0, 200)]
    assert threshold_at_precision(y, s, 0.99) is not None          # reached on 7 pairs
    assert threshold_at_precision(y, s, 0.99, min_accepted=50) is None


def test_min_accepted_keeps_reachable_targets():
    y = np.r_[np.ones(100), np.zeros(100)].astype(int)
    s = np.linspace(1, 0, 200)
    t = threshold_at_precision(y, s, 1.0, min_accepted=50)
    assert t == pytest.approx(s[99])                                 # all 100 positives, no FP


def test_ties_are_one_threshold():
    y = [1, 0, 1, 1]
    s = [0.9, 0.9, 0.5, 0.5]
    # cuts: both 0.9 pairs (P = 1/2), then all four (P = 3/4); never 1/1 at t = 0.9
    assert threshold_at_precision(y, s, 0.6) == pytest.approx(0.5)
    assert threshold_at_precision(y, s, 0.8) is None
    assert threshold_at_precision(y, s, 0.75, min_accepted=5) is None


def test_rejects_bad_min_accepted():
    with pytest.raises(ValueError):
        threshold_at_precision([1], [0.5], 0.9, min_accepted=0)
