import numpy as np

from semcache.plots import plot_e1


def test_e1_figure_is_saved_with_metrics_in_its_name(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.4
    s = y + rng.normal(0, 0.7, 500)            # informative but noisy scores
    point = {"t": 1.2, "precision": 0.91, "recall": 0.12, "recall_lo": 0.08,
             "recall_hi": 0.16, "accepted": 40, "tp": 36, "fp": 4, "fn": 160}
    results = [{"target": 0.90, "split": split, **point} for split in ("validation", "test")]

    path = plot_e1("b1", y, s, y, s, results, (0.90, 0.95), 50, out_dir=tmp_path)

    assert path.exists() and path.stat().st_size > 0
    assert path.name.startswith("e1_b1_prauc") and "_p90-r0.120_p95-na_" in path.name
