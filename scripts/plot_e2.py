"""E2 figure: the quality-latency trade-off (RQ2) and latency against cache size.

Reads results/latency.csv (written by scripts/latency.py) and takes, for each verifier
and cache size, the median over all runs with --threads 1. Quality is the E1 test recall
at target P >= 0.90 (README, "E1 summary") and the E3 saved-call rate at P >= 0.90
(README, "E3"); update RECALL_P90 and SAVED_P90 when E1 or E3 is rerun.

  python -m scripts.plot_e2            # writes results/figures/e2_latency.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd               # noqa: E402

# E1 test recall at target P >= 0.90. M3 is left out: on labelled pairs it scores like
# M2, so its recall gain can only be measured in the cache simulation (E3).
RECALL_P90 = {"b1": 0.081, "b2": 0.011, "b3": 0.179, "m1": 0.174, "m2": 0.421}
# E3 saved-call rate (%) at target P >= 0.90; M3 with k = 5, as timed by latency.py.
SAVED_P90 = {"b0": 0.08, "b1": 2.15, "b2": 0.26, "b3": 3.68, "m1": 4.26, "m2": 6.79,
             "m3": 6.99}
ORACLE_SAVED = 16.3
LABELS = {"b0": "B0 exact", "b1": "B1 cosine", "b2": "B2 logistic reg.", "b3": "B3 MLP",
          "m1": "M1 bi-encoder", "m2": "M2 cross-encoder", "m3": "M3 retrieve+rerank"}
COLORS = {"b0": "#7F7F7F", "b1": "#1F77B4", "b2": "#FF7F0E", "b3": "#2CA02C",
          "m1": "#9467BD", "m2": "#D62728", "m3": "#8C564B"}
STAGES = (("encode_ms", "encode", "#4C78A8"), ("search_ms", "search", "#F58518"),
          ("score_ms", "score", "#54A24B"))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Median, min and max over runs of each verifier at each cache size (1 thread)."""
    df = df[df["threads"] == 1]
    g = df.groupby(["verifier", "cache_size"])
    out = g[["encode_ms", "search_ms", "score_ms", "total_ms", "total_p90_ms"]].median()
    out["total_min"] = g["total_ms"].min()
    out["total_max"] = g["total_ms"].max()
    out["runs"] = g.size()
    return out.reset_index()


def plot(df: pd.DataFrame, out: Path) -> Path:
    s = summarize(df)
    full = s["cache_size"].max()
    main = s[s["cache_size"] == full].set_index("verifier")

    fig, (ax1, ax3, ax2) = plt.subplots(1, 3, figsize=(17, 4.6))
    xlabel = f"median latency per request (ms, 1 thread, cache {full:,})"

    def scatter(ax, values: dict, ylabel: str, title: str, below=()) -> None:
        """`below`: verifiers whose label goes under the point (B3 and M1 are close)."""
        shown = [v for v in main.index if values.get(v) is not None]
        for v in shown:
            r = main.loc[v]
            err = [[r["total_ms"] - r["total_min"]], [r["total_max"] - r["total_ms"]]]
            ax.errorbar(r["total_ms"], values[v], xerr=err, fmt="o", ms=8, capsize=3,
                        color=COLORS.get(v))
            ax.annotate(LABELS.get(v, v), (r["total_ms"], values[v]),
                        textcoords="offset points", xytext=(8, -12) if v in below else (8, 4))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(0, 1.55 * main.loc[shown, "total_ms"].max())   # room for the labels
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)

    # Left: E1 recall at P >= 0.90 (M3 scores labelled pairs like M2, so it is left out).
    scatter(ax1, {v: None if r is None else 100 * r for v, r in RECALL_P90.items()},
            "E1 test recall at target P ≥ 0.90 (%)", "RQ2: E1 recall vs. latency",
            below=("m1",))
    # Middle: E3 saved-call rate at P >= 0.90, which shows what M3's extra cost buys.
    scatter(ax3, SAVED_P90, "E3 saved-call rate at target P ≥ 0.90 (%)",
            f"RQ2: saved LLM calls vs. latency (oracle {ORACLE_SAVED}%)", below=("b3",))

    # Right: stacked stage times for each verifier at each cache size.
    sizes = sorted(s["cache_size"].unique())
    swept = [v for v in ("b1", "m1", "m2", "m3")
             if (s["verifier"] == v).sum() > 1 and v in set(s["verifier"])]
    width = 0.8 / max(len(swept), 1)
    for j, v in enumerate(swept):
        rows = s[s["verifier"] == v].set_index("cache_size").reindex(sizes)
        x = [i + (j - (len(swept) - 1) / 2) * width for i in range(len(sizes))]
        bottom = [0.0] * len(sizes)
        for col, stage, color in STAGES:
            vals = rows[col].fillna(0).tolist()
            ax2.bar(x, vals, width * 0.95, bottom=bottom, color=color,
                    label=stage if j == 0 else None, edgecolor="white", linewidth=0.5)
            bottom = [b + h for b, h in zip(bottom, vals)]
        for xi, top in zip(x, bottom):
            ax2.text(xi, top, LABELS.get(v, v).split()[0], ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(range(len(sizes)), [f"{n:,}" for n in sizes])
    ax2.set_xlabel("cached questions")
    ax2.set_ylabel("median time per request (ms)")
    ax2.set_title("Latency by stage and cache size (1 thread)")
    ax2.legend(frameon=False)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="results/latency.csv")
    ap.add_argument("--out", default="results/figures/e2_latency.png")
    args = ap.parse_args(argv)
    df = pd.read_csv(args.csv)
    print(summarize(df).round(2).to_string(index=False))
    print(f"Figure saved to {plot(df, Path(args.out))}")


if __name__ == "__main__":
    main()
