"""E1 figure: precision-recall curves, precision/recall against the threshold,
and a table of every operating point that evaluate.py prints."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                     # write files only, never open a window
import matplotlib.pyplot as plt           # noqa: E402
import numpy as np                        # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from semcache.metrics import pr_auc       # noqa: E402

TARGET_COLORS = {0.90: "tab:green", 0.95: "tab:orange", 0.99: "tab:red"}


def figure_name(name: str, auc: float, results: list[dict], targets) -> str:
    """e.g. e1_b1_prauc0.725_p90-r0.081_p95-na_p99-na_20261022-153012.png"""
    parts = [f"e1_{name}", f"prauc{auc:.3f}"]
    for target in targets:
        test = [r for r in results if r["target"] == target and r["split"] == "test"]
        tag = f"p{round(target * 100)}"
        parts.append(f"{tag}-r{test[0]['recall']:.3f}" if test else f"{tag}-na")
    parts.append(datetime.now().strftime("%Y%m%d-%H%M%S"))
    return "_".join(parts) + ".png"


def plot_e1(name: str, y_val, s_val, y_test, s_test, results: list[dict], targets,
            min_accepted: int, out_dir: str = "results/figures") -> Path:
    """Draw the E1 figure and save it under out_dir; returns the file path.

    `results` holds one dict per reported operating point, with keys target, split,
    t, precision, recall, recall_lo, recall_hi, accepted, tp, fp, fn.
    """
    y_val, y_test = np.asarray(y_val).astype(bool), np.asarray(y_test).astype(bool)
    auc_val, auc_test = pr_auc(y_val, s_val), pr_auc(y_test, s_test)

    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=(3, 1.1), hspace=0.25, wspace=0.2)
    ax_pr, ax_t, ax_tab = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])

    # Left: precision-recall curves, target lines and operating points.
    for y, s, label, style in ((y_test, s_test, f"test (PR-AUC {auc_test:.3f})", "-"),
                               (y_val, s_val, f"validation (PR-AUC {auc_val:.3f})", "--")):
        precision, recall, _ = precision_recall_curve(y, s)
        ax_pr.plot(recall, precision, style, color="tab:blue", alpha=1 if style == "-" else 0.5,
                   label=label)
    ax_pr.axhline(y_test.mean(), color="gray", lw=1,
                  label=f"random ranking (positive rate {y_test.mean():.3f})")
    reached = 0
    for target in targets:
        color = TARGET_COLORS.get(target, "black")
        ax_pr.axhline(target, color=color, ls=":", lw=1)
        points = {r["split"]: r for r in results if r["target"] == target}
        if not points:
            ax_pr.text(0.99, target + 0.005, f"P ≥ {target:.2f}: unreachable", color=color,
                       ha="right", va="bottom", fontsize=9)
            continue
        for split, marker in (("validation", "o"), ("test", "s")):
            r = points[split]
            ax_pr.plot(r["recall"], r["precision"], marker, color=color, ms=8,
                       mfc="none" if split == "validation" else color)
        r = points["test"]
        ax_pr.annotate(f"P ≥ {target:.2f}: t = {r['t']:.4f}\ntest P = {r['precision']:.3f}, "
                       f"R = {r['recall']:.3f}", (r["recall"], r["precision"]),
                       xytext=(0.45, 0.80 - 0.11 * reached), textcoords="axes fraction",
                       color=color, fontsize=9,
                       bbox=dict(boxstyle="round", fc="white", ec=color, alpha=0.9),
                       arrowprops=dict(arrowstyle="->", color=color))
        reached += 1
    ax_pr.plot([], [], "ko", mfc="none", label="operating point, validation")
    ax_pr.plot([], [], "ks", label="operating point, test")
    ax_pr.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1),
              ylim=(min(y_test.mean(), y_val.mean()) - 0.05, 1.03),
              title="Precision-recall curve")
    ax_pr.legend(loc="lower left", fontsize=9)
    ax_pr.grid(alpha=0.3)

    # Right: precision and recall on test as the threshold t moves.
    precision, recall, thresholds = precision_recall_curve(y_test, s_test)
    ax_t.plot(thresholds, precision[:-1], color="tab:blue", label="precision (test)")
    ax_t.plot(thresholds, recall[:-1], color="tab:purple", label="recall (test)")
    for r in results:
        if r["split"] == "test":
            ax_t.axvline(r["t"], color=TARGET_COLORS.get(r["target"], "black"), ls=":",
                         label=f"t for P ≥ {r['target']:.2f} = {r['t']:.4f}")
    ax_t.set(xlabel="Threshold t (accept if score ≥ t)", ylabel="Value", ylim=(0, 1.01),
             title="Precision and recall against the threshold (test)")
    ax_t.legend(loc="center left", fontsize=9)
    ax_t.grid(alpha=0.3)

    # Bottom: the numbers evaluate.py prints, one row per operating point.
    columns = ["Target", "Split", "t", "Precision", "Recall", "Recall 95% CI", "Accepted",
               "TP", "FP", "FN", "False-hit rate"]
    widths = [0.08, 0.09, 0.08, 0.08, 0.07, 0.13, 0.08, 0.07, 0.07, 0.07, 0.09]
    rows = []
    for target in targets:
        points = [r for r in results if r["target"] == target]
        if not points:
            rows.append([f"P ≥ {target:.2f}", "-", "unreachable"] + ["-"] * 8)
        for r in points:
            rows.append([f"P ≥ {target:.2f}", r["split"], f"{r['t']:.4f}",
                         f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                         f"{r['recall_lo']:.4f} – {r['recall_hi']:.4f}",
                         f"{r['accepted']:,}", f"{r['tp']:,}", f"{r['fp']:,}", f"{r['fn']:,}",
                         f"{1 - r['precision']:.4f}"])
    ax_tab.axis("off")
    table = ax_tab.table(cellText=rows, colLabels=columns, colWidths=widths, loc="upper center",
                         cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    ax_tab.text(0.5, -0.05, f"unreachable: no validation threshold that accepts ≥ {min_accepted} "
                "pairs reaches the target precision.  t is chosen on validation and applied "
                "unchanged to test.", transform=ax_tab.transAxes, ha="center", va="top",
                fontsize=9, color="dimgray")

    fig.suptitle(f"E1 pair classification: {name}  |  test PR-AUC {auc_test:.3f}\n"
                 f"{len(y_test):,} test pairs, {len(y_val):,} validation pairs, "
                 f"min_accepted = {min_accepted}", fontsize=13)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / figure_name(name, auc_test, results, targets)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
