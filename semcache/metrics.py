"""E1 metrics: thresholds chosen on validation data, recall at a precision target."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def threshold_at_precision(y, s, target: float, min_accepted: int = 1) -> float | None:
    """Lowest threshold t at which predicting s >= t reaches precision >= target.

    Only thresholds that accept at least `min_accepted` pairs are considered, so a
    target is not "reached" on a handful of top-scored pairs (e.g. 7/7 = 1.0).
    Call this on validation scores; returns None if no threshold reaches the target.
    """
    if min_accepted < 1:
        raise ValueError("min_accepted must be at least 1")
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="stable")
    s_sorted, tp = s[order], np.cumsum(y[order])
    # Tied scores share one threshold, so cut only after the last of each tie.
    cut = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    accepted = np.flatnonzero(cut) + 1
    precision = tp[cut] / accepted
    ok = np.flatnonzero((precision >= target) & (accepted >= min_accepted))
    return float(s_sorted[cut][ok[-1]]) if ok.size else None


def precision_recall_at(y, s, t: float) -> tuple[float, float]:
    """Precision and recall of the rule s >= t."""
    y, pred = np.asarray(y).astype(bool), np.asarray(s) >= t
    tp = np.sum(pred & y)
    precision = tp / pred.sum() if pred.any() else float("nan")
    return float(precision), float(tp / y.sum())


def pr_auc(y, s) -> float:
    """Area under the precision-recall curve (average precision)."""
    return float(average_precision_score(y, s))


def bootstrap_ci(y, s, t: float, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> dict:
    """Percentile confidence intervals of precision and recall at a fixed t.

    Resamples test pairs with replacement. Pairs from one connected group are
    correlated, so resampling whole groups would give slightly wider intervals.
    """
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    stats = np.array([precision_recall_at(y[i], s[i], t)
                      for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))])
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return {"precision": (lo[0], hi[0]), "recall": (lo[1], hi[1])}
