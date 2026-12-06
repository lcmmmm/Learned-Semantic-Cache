"""E3 figure: the LLM calls a semantic cache saves (RQ3).

Left: hits as a share of all requests at one precision target, split into correct hits
(saved LLM calls) and false hits, with the oracle ceiling. Right: the saved-call rate
over a sliding window of the request stream, which grows as the cache fills.

Reads the run summaries in results/e3.csv and the per-request records in results/e3/,
both written by scripts/simulate.py.

  python -m scripts.plot_e3                  # writes figures/e3_cache.png
  python -m scripts.plot_e3 --target 0.95
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402
import pandas as pd                             # noqa: E402
from matplotlib.patches import Patch            # noqa: E402
from matplotlib.ticker import FuncFormatter     # noqa: E402

from scripts.plot_e2 import COLORS, LABELS      # noqa: E402  (one palette for all figures)

# (verifier, k) from left to right; k only for M3.
BARS = (("b0", None), ("b1", None), ("b2", None), ("b3", None), ("m1", None),
        ("m2", None), ("m3", 1), ("m3", 5), ("m3", 10))
LINES = (("b0", None), ("b1", None), ("b2", None), ("b3", None), ("m1", None),
         ("m2", None), ("m3", 5))


def label(v: str, k: int | None, sep: str = "\n") -> str:
    name = LABELS.get(v, v).split()[0]
    return f"{name}{sep}k = {k}" if k else name


def records_name(v: str, k: int | None, target: float, seed: int) -> str:
    """File name of a run's per-request records, as scripts/simulate.py writes it."""
    return (v + (f"_k{k}" if k else "") + ("" if v == "b0" else f"_p{target:g}")
            + f"_seed{seed}.csv")


def load_summary(path, target: float, seed: int) -> dict:
    """(verifier, k) -> the latest summary row of that run at `target` (B0 has none)."""
    df = pd.read_csv(path)
    keep = (df["seed"] == seed) & ((df["target"] - target).abs().lt(1e-9)
                                   | df["verifier"].eq("b0"))
    out = {}
    for r in df[keep].itertuples(index=False):      # a rerun replaces the earlier row
        out[(r.verifier, None if pd.isna(r.k) else int(r.k))] = r
    return out


def plot_hits(ax, summary: dict, target: float) -> None:
    shown = [run for run in BARS if run in summary]
    for i, (v, k) in enumerate(shown):
        r = summary[(v, k)]
        saved = 100 * r.saved_call_rate
        wrong = 100 * r.wrong_hits / r.requests
        ax.bar(i, saved, 0.7, color=COLORS[v])
        ax.bar(i, wrong, 0.7, bottom=saved, color=COLORS[v], alpha=0.35, hatch="///",
               edgecolor="white", linewidth=0)
        ax.text(i, saved + wrong + 0.2, f"{saved:.1f}" if saved >= 1 else f"{saved:.2f}",
                ha="center", va="bottom", fontsize=8)
    oracle = 100 * summary[shown[0]].oracle_rate
    ax.axhline(oracle, color="black", ls="--", lw=1)
    ax.text(len(shown) - 0.6, oracle + 0.2, f"oracle {oracle:.1f}%", ha="right",
            va="bottom", fontsize=9)
    ax.set_xticks(range(len(shown)), [label(v, k) for v, k in shown])
    ax.set_ylim(0, 1.15 * oracle)
    ax.set_ylabel("share of requests (%)")
    ax.set_title(f"RQ3: cache hits at target P ≥ {target:g}")
    ax.legend(handles=[Patch(color="0.4", label="correct hit (saved LLM call); number = %"),
                       Patch(facecolor="0.4", alpha=0.35, hatch="///", edgecolor="white",
                             label="false hit")],
              frameon=False, loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def plot_stream(ax, records_dir, target: float, seed: int, window: int) -> None:
    oracle = None
    for v, k in LINES:
        path = Path(records_dir) / records_name(v, k, target, seed)
        if not path.exists():
            print(f"{path} not found; {label(v, k, ', ')} left out")
            continue
        rec = pd.read_csv(path, usecols=["correct", "cluster_seen"])
        x = range(1, len(rec) + 1)
        rate = rec["correct"].astype(str).eq("True").rolling(window).mean()
        ax.plot(x, 100 * rate, color=COLORS[v], lw=1.5, label=label(v, k, ", "))
        if oracle is None:              # every run replays the same stream
            oracle = rec["cluster_seen"].astype(str).eq("True").rolling(window).mean()
    if oracle is not None:
        ax.plot(x, 100 * oracle, "k--", lw=1, label="oracle")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:,.0f}"))
    ax.set_xlabel("requests so far")
    ax.set_ylabel(f"saved-call rate over the last {window:,} requests (%)")
    ax.set_title(f"Savings as the cache fills (target P ≥ {target:g})")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)


def plot(summary_csv, records_dir, out: Path, target: float = 0.9, seed: int = 0,
         window: int = 5000) -> Path:
    summary = load_summary(summary_csv, target, seed)
    if not summary:
        raise SystemExit(f"no runs at target {target:g}, seed {seed} in {summary_csv}")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    plot_hits(ax1, summary, target)
    plot_stream(ax2, records_dir, target, seed, window)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="results/e3.csv")
    ap.add_argument("--records-dir", default="results/e3")
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=5000,
                    help="requests in the sliding window of the right panel")
    ap.add_argument("--out", default="figures/e3_cache.png")
    args = ap.parse_args(argv)
    out = plot(args.summary, args.records_dir, Path(args.out), args.target, args.seed,
               args.window)
    print(f"Figure saved to {out}")


if __name__ == "__main__":
    main()
