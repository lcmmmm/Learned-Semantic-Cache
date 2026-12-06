"""Diagnose the high-precision end of B2's precision-recall curve.

Usage:  python -m scripts.pr_diagnostic [--model checkpoints/b2.joblib]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from semcache.metrics import threshold_at_precision
from semcache.verifiers.baselines import LogisticRegressionVerifier


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="checkpoints/b2.joblib")
    ap.add_argument("--data-dir", default="data/processed")
    args = ap.parse_args()

    val = pd.read_csv(f"{args.data_dir}/val.csv", keep_default_na=False)
    y = val["is_duplicate"].to_numpy(dtype=int)

    b2 = LogisticRegressionVerifier()
    b2.load(args.model)
    x = b2.features(val["question1"], val["question2"])   # unscaled; column 0 is cosine
    s = b2.score(val["question1"], val["question2"])

    precision, recall, thresholds = precision_recall_curve(y, s)
    precision, recall = precision[:-1], recall[:-1]        # align with thresholds

    print(f"\nValidation: {len(y):,} pairs, positive rate = {y.mean():.3f}")

    print("\n1) Best precision at each recall level (interpolated)")
    for r in (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
        ok = recall >= r
        print(f"   recall >= {r:4.2f}: max precision = {precision[ok].max():.4f}")

    print("\n2) Lowest threshold reaching each precision target")
    for target in (0.90, 0.95, 0.99):
        ok = precision >= target
        if ok.any():
            i = np.flatnonzero(ok)[0]                      # thresholds are increasing
            print(f"   P >= {target}: sklearn t = {thresholds[i]:.6f}, "
                  f"recall = {recall[i]:.4f}, accepted = {int((s >= thresholds[i]).sum())}")
        else:
            print(f"   P >= {target}: unreachable")
        print(f"              metrics.threshold_at_precision t = "
              f"{threshold_at_precision(y, s, target)}")

    print("\n3) Label noise: positive rate among the most similar pairs (raw cosine)")
    cos = x[:, 0]
    for lo in (0.90, 0.95, 0.98, 0.99):
        m = cos >= lo
        if m.any():
            print(f"   cos >= {lo:.2f}: {int(m.sum()):6,} pairs, positive rate = {y[m].mean():.3f}")


if __name__ == "__main__":
    main()
