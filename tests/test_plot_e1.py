"""Smoke test for the E1 figure (scripts/plot_e1.py), with cached scores."""
import numpy as np
import pandas as pd
import pytest

from scripts.plot_e1 import SHOWN, main, operating_points


def test_operating_points_use_the_validation_threshold():
    y = np.array([1] * 60 + [0] * 40)
    s = np.r_[np.linspace(1, 0.5, 60), np.linspace(0.4, 0, 40)]   # perfect ranking
    points = operating_points(y, s, y, s)
    # the lowest validation threshold that reaches the target also admits a few negatives
    assert points == {0.90: pytest.approx((60 / 66, 1.0)), 0.95: pytest.approx((60 / 63, 1.0))}
    assert operating_points(y, -s, y, -s) == {}                    # reversed: unreachable


def test_plot_e1_draws_from_cached_scores(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    data = pd.DataFrame({"question1": ["a"] * 200, "question2": ["b"] * 200,
                         "is_duplicate": y})
    for split in ("val", "test"):
        data.to_csv(tmp_path / f"{split}.csv", index=False)
    for v in SHOWN:                     # cached scores: no model is loaded
        np.savez(tmp_path / f"{v}.npz", val=y + rng.normal(0, 0.3, 200),
                 test=y + rng.normal(0, 0.3, 200))
    out = tmp_path / "e1.png"
    main(["--data-dir", str(tmp_path), "--scores-dir", str(tmp_path), "--out", str(out)])
    assert out.stat().st_size > 0
