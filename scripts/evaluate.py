"""E1: pair classification on the test split for one verifier."""
import argparse

import pandas as pd
import numpy as np
from semcache.data import SPLITS
from semcache.metrics import bootstrap_ci, pr_auc, precision_recall_at, threshold_at_precision
from semcache.plots import plot_e1
from semcache.verifiers import VERIFIERS
from semcache.verifiers.baselines import FEATURE_GROUPS

# 0.95 and 0.99 are the proposal's false-hit budgets (5%, 1%); 0.90 (10%) is added
# because frozen-encoder verifiers cannot reach 0.95 at any useful recall on QQP.
TARGETS = (0.90, 0.95, 0.99)
MIN_ACCEPTED = 50   # a validation threshold must accept at least this many pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("verifier", choices=sorted(VERIFIERS))
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--save-model", default=None)
    ap.add_argument("--load-model", default=None)
    ap.add_argument("--drop-features", nargs="+", default=[], choices=FEATURE_GROUPS,
                    help="B2 ablation: feature groups to leave out of x")
    ap.add_argument("--min-accepted", type=int, default=MIN_ACCEPTED,
                    help="minimum validation pairs a threshold must accept (default %(default)s)")
    ap.add_argument("--fig-dir", default="results/figures",
                    help="folder for the E1 figure (default %(default)s)")
    args = ap.parse_args()

    if args.save_model and args.verifier not in ("b2", "b3"):
        ap.error("--save-model currently supports b2 and b3 only.")
    if args.load_model and args.verifier not in ("b2", "b3", "m1", "m2"):
        ap.error("--load-model currently supports b2, b3, m1 and m2 only (for m1 and m2 "
                 "it is the checkpoint folder; default checkpoints/m1, checkpoints/m2).")

    if args.drop_features and args.verifier != "b2":
        ap.error("--drop-features currently supports b2 only.")
    if args.drop_features and args.load_model:
        ap.error("--drop-features applies when fitting; a loaded model keeps its own groups.")

    train, val, test = (pd.read_csv(f"{args.data_dir}/{s}.csv", keep_default_na=False)
                        for s in SPLITS)

    kwargs = {}
    if args.drop_features:
        kwargs["groups"] = [g for g in FEATURE_GROUPS if g not in args.drop_features]
    verifier = VERIFIERS[args.verifier](**kwargs)

    if args.load_model:
        verifier.load(args.load_model)
    else:
        verifier.fit(train, val)

    if args.save_model:
        verifier.save(args.save_model)
    s_val = verifier.score(val["question1"].tolist(), val["question2"].tolist())
    s_test = verifier.score(test["question1"].tolist(), test["question2"].tolist())

    y_val, y_test = val["is_duplicate"], test["is_duplicate"]
    if not verifier.has_threshold:
        report("operating point", operating_point(y_test, s_test, 1.0))
        return
    print(f"{verifier.name}: test PR-AUC = {pr_auc(y_test, s_test):.3f}")
    results = []
    for target in TARGETS:
        t = threshold_at_precision(y_val, s_val, target, min_accepted=args.min_accepted)
        if t is None:
            print(f"  P >= {target}: unreachable (no validation threshold accepting "
                  f">= {args.min_accepted} pairs reaches the target)")
            continue
        for split, y, s in (("validation", y_val, s_val), ("test", y_test, s_test)):
            point = operating_point(y, s, t)
            report(f"{split}, target P >= {target}", point)
            results.append({"target": target, "split": split, **point})

    path = plot_e1(verifier.name, y_val, s_val, y_test, s_test, results, TARGETS,
                   args.min_accepted, args.fig_dir)
    print(f"Figure saved to {path}")


def operating_point(y, s, t: float) -> dict:
    """Counts, precision, recall and its bootstrap CI for the rule s >= t."""
    y, s = np.asarray(y).astype(bool), np.asarray(s)
    predicted = s >= t
    p, r = precision_recall_at(y, s, t)
    lo, hi = bootstrap_ci(y, s, t)["recall"]
    return {"t": t, "precision": p, "recall": r, "recall_lo": lo, "recall_hi": hi,
            "accepted": int(predicted.sum()), "tp": int(np.sum(predicted & y)),
            "fp": int(np.sum(predicted & ~y)), "fn": int(np.sum(~predicted & y))}


def report(label: str, point: dict) -> None:
    print(f"  {label}: t = {point['t']:.8f}, precision = {point['precision']:.6f}, "
          f"recall = {point['recall']:.6f} "
          f"(95% CI {point['recall_lo']:.6f}-{point['recall_hi']:.6f})")
    print(f"    accepted = {point['accepted']}, TP = {point['tp']}, FP = {point['fp']}, "
          f"FN = {point['fn']}, false-hit rate = {1 - point['precision']:.6f}")


if __name__ == "__main__":
    main()
