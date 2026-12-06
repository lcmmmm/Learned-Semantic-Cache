"""E1 figure: test precision-recall curves of all verifiers (RQ1).

Scores the validation and test pairs with each verifier, caching the scores in
results/e1_scores/ so that a rerun only redraws. Each threshold is chosen on validation
as in scripts/evaluate.py, and the resulting test operating points are marked for the
targets P >= 0.90 and 0.95. Left: the full curves; right: the high-precision region.

  python -m scripts.plot_e1                  # writes figures/e1_pr.png
  python -m scripts.plot_e1 --rescore m2     # score m2 again (e.g. after retraining)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from sklearn.metrics import precision_recall_curve    # noqa: E402

from scripts.plot_e2 import COLORS, LABELS            # noqa: E402  (one palette)
from semcache.metrics import precision_recall_at, pr_auc, threshold_at_precision  # noqa: E402

SHOWN = ("b1", "b2", "b3", "m1", "m2")
TARGETS = {0.90: "o", 0.95: "s"}        # target -> marker of its operating point
MIN_ACCEPTED = 50                       # as in scripts/evaluate.py


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--scores-dir", default="results/e1_scores")
    ap.add_argument("--rescore", nargs="*", default=[], choices=SHOWN, metavar="verifier",
                    help="verifiers to score again instead of reading cached scores")
    ap.add_argument("--b2", default="checkpoints/b2.joblib")
    ap.add_argument("--b3", default="checkpoints/b3.pt")
    ap.add_argument("--m1", default="checkpoints/m1")
    ap.add_argument("--m2", default="checkpoints/m2")
    ap.add_argument("--out", default="figures/e1_pr.png")
    return ap.parse_args(argv)


def make_verifier(name: str, args):
    from semcache.verifiers import VERIFIERS
    if name in ("m1", "m2"):
        return VERIFIERS[name](getattr(args, name))
    verifier = VERIFIERS[name]()
    if name in ("b2", "b3"):
        verifier.load(getattr(args, name))
    return verifier


def load_scores(name: str, val: pd.DataFrame, test: pd.DataFrame, args) -> dict:
    """{"val": ..., "test": ...} scores of one verifier, from the cache if present."""
    path = Path(args.scores_dir) / f"{name}.npz"
    if path.exists() and name not in args.rescore:
        return dict(np.load(path))
    print(f"Scoring validation and test pairs with {name}...", flush=True)
    verifier = make_verifier(name, args)
    out = {split: np.asarray(verifier.score(df["question1"].tolist(),
                                            df["question2"].tolist()), dtype=float)
           for split, df in (("val", val), ("test", test))}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def operating_points(y_val, s_val, y_test, s_test) -> dict:
    """target -> (test precision, test recall) at the threshold chosen on validation."""
    points = {}
    for target in TARGETS:
        t = threshold_at_precision(y_val, s_val, target, min_accepted=MIN_ACCEPTED)
        if t is not None:
            points[target] = precision_recall_at(y_test, s_test, t)
    return points


def plot(curves: dict, positive_rate: float, out: Path) -> Path:
    """curves: verifier -> (y_test, s_test, operating points)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for v, (y, s, points) in curves.items():
        precision, recall, _ = precision_recall_curve(y, s)
        for ax in (ax1, ax2):
            ax.plot(recall, precision, color=COLORS[v], lw=1.5,
                    label=f"{LABELS[v]} (PR-AUC {pr_auc(y, s):.3f})")
        for target, (p, r) in points.items():
            ax2.plot(r, p, TARGETS[target], color=COLORS[v], ms=8, mec="black", mew=0.8)
    ax1.axhline(positive_rate, color="gray", lw=1, label="random ranking")
    for target in TARGETS:
        ax2.axhline(target, color="black", ls=":", lw=1)
        ax2.text(0.495, target + 0.002, f"target P ≥ {target:.2f}", ha="right",
                 va="bottom", fontsize=8)
    for target, marker in TARGETS.items():         # legend entries for the markers
        ax2.plot([], [], marker, color="0.6", mec="black", mew=0.8, ls="none",
                 label=f"test point, threshold for P ≥ {target:.2f} on validation")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.01)
    ax1.set_title("RQ1: test precision-recall curves")
    ax1.legend(frameon=False, loc="lower left", fontsize=8)
    ax2.set_xlim(0, 0.5)
    ax2.set_ylim(0.8, 1.0)
    ax2.set_title("High-precision region")
    ax2.legend(handles=ax2.get_legend_handles_labels()[0][-len(TARGETS):],
               frameon=False, loc="upper right", fontsize=8)
    for ax in (ax1, ax2):
        ax.set_xlabel("recall")
        ax.set_ylabel("precision (1 − false-hit rate)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main(argv=None) -> None:
    args = parse_args(argv)
    val, test = (pd.read_csv(f"{args.data_dir}/{s}.csv", keep_default_na=False)
                 for s in ("val", "test"))
    y_val, y_test = val["is_duplicate"].to_numpy(), test["is_duplicate"].to_numpy()
    curves = {}
    for v in SHOWN:
        s = load_scores(v, val, test, args)
        points = operating_points(y_val, s["val"], y_test, s["test"])
        curves[v] = (y_test, s["test"], points)
        shown = ", ".join(f"P >= {t:.2f}: {p:.3f} / {100 * r:.1f}%"
                          for t, (p, r) in points.items()) or "no target reached"
        print(f"{v}: test PR-AUC {pr_auc(y_test, s['test']):.3f}; precision / recall {shown}")
    print(f"Figure saved to {plot(curves, y_test.mean(), Path(args.out))}")


if __name__ == "__main__":
    main()
