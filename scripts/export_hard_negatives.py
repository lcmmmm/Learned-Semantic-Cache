"""Export the highest-scored validation non-duplicates (B2's would-be false hits) for manual review.

Uses validation data only, so the inspection does not leak into test results.

Usage:
    python -m scripts.export_hard_negatives                       # top 100 by B2 score
    python -m scripts.export_hard_negatives --by cos --n 200      # top 200 by raw cosine

Open the CSV in Excel and fill in `category` for each row, e.g.
    label_noise   : the two questions really can share one answer (label is wrong)
    detail        : differ in one key detail (number, year, product, entity, negation)
    scope         : one question is broader or narrower than the other
    other         : anything else (explain in `note`)
"""
import argparse
from pathlib import Path

import pandas as pd

from semcache.verifiers.baselines import LogisticRegressionVerifier


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="checkpoints/b2.joblib")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--by", choices=("b2", "cos"), default="b2",
                    help="rank negatives by B2 probability or by raw cosine similarity")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="results/hard_negatives_val.csv")
    args = ap.parse_args()

    val = pd.read_csv(f"{args.data_dir}/val.csv", keep_default_na=False)
    b2 = LogisticRegressionVerifier()
    b2.load(args.model)

    q1, q2 = val["question1"].tolist(), val["question2"].tolist()
    val["cos"] = b2.features(q1, q2)[:, 0] if b2.groups[0] == "cos" else \
        (b2.encoder.encode(q1) * b2.encoder.encode(q2)).sum(axis=1)
    val["b2_score"] = b2.score(q1, q2)

    neg = val[val["is_duplicate"] == 0]
    key = "b2_score" if args.by == "b2" else "cos"
    top = neg.sort_values(key, ascending=False).head(args.n)

    out = top[["question1", "question2", "cos", "b2_score"]].round(4).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    out["category"] = ""
    out["note"] = ""

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")   # utf-8-sig opens cleanly in Excel
    print(f"Wrote {len(out)} validation negatives ranked by {key} to {path}")
    print(f"  {key} range: {out[key].min():.4f} - {out[key].max():.4f}")


if __name__ == "__main__":
    main()
