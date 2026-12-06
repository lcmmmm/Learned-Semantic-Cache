"""Print example pairs with a verifier's scores, to see what the verifier does.

Uses the validation split by default, so looking at examples never touches the test set.

Usage:
    python -m scripts.show_examples b1                 # 5 pairs per group
    python -m scripts.show_examples b1 --n 10
    python -m scripts.show_examples b2 --load-model checkpoints/b2.joblib
"""
import argparse

import numpy as np
import pandas as pd

from semcache.verifiers import VERIFIERS


def cut(text: str, width: int = 90) -> str:
    return text if len(text) <= width else text[:width - 3] + "..."


def show(title: str, rows: pd.DataFrame, n: int) -> None:
    print(f"\n== {title} ==")
    for _, r in rows.head(n).iterrows():
        label = "dup" if r["is_duplicate"] else "not dup"
        print(f"  {r['score']:.4f}  {label:<8} Q1: {cut(r['question1'])}")
        print(f"  {'':<16} Q2: {cut(r['question2'])}")


def explain_b1(verifier, q1: str, q2: str) -> None:
    """Show that B1's score is the dot product of two unit-length embeddings."""
    u, v = verifier.encoder.encode([q1])[0], verifier.encoder.encode([q2])[0]
    np.set_printoptions(precision=4, suppress=True)
    print("\n== How B1 scores one pair ==")
    print(f"  Q1: {cut(q1)}")
    print(f"  Q2: {cut(q2)}")
    print(f"  u (first 5 of {len(u)} numbers) = {u[:5]}   length |u| = {np.linalg.norm(u):.4f}")
    print(f"  v (first 5 of {len(v)} numbers) = {v[:5]}   length |v| = {np.linalg.norm(v):.4f}")
    print(f"  u * v, elementwise (first 5)  = {(u * v)[:5]}")
    print(f"  sum of all {len(u)} products   = {np.sum(u * v):.4f}  <- the B1 score (cosine)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("verifier", choices=sorted(VERIFIERS))
    ap.add_argument("--split", default="val", choices=("train", "val"))
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--n", type=int, default=5, help="pairs shown per group")
    ap.add_argument("--load-model", default=None, help="saved model for verifiers that train")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(f"{args.data_dir}/{args.split}.csv", keep_default_na=False)
    verifier = VERIFIERS[args.verifier]()
    if args.load_model:
        verifier.load(args.load_model)
    else:
        train = pd.read_csv(f"{args.data_dir}/train.csv", keep_default_na=False)
        val = pd.read_csv(f"{args.data_dir}/val.csv", keep_default_na=False)
        verifier.fit(train, val)       # B0 and B1 learn nothing here

    df["score"] = verifier.score(df["question1"].tolist(), df["question2"].tolist())
    dup = df["is_duplicate"] == 1
    print(f"\n{verifier.name} on {args.split}: {len(df):,} pairs; mean score "
          f"{df.loc[dup, 'score'].mean():.4f} for duplicates, "
          f"{df.loc[~dup, 'score'].mean():.4f} for non-duplicates")

    sample = df.sample(args.n, random_state=args.seed)
    if args.verifier == "b1":
        explain_b1(verifier, sample.iloc[0]["question1"], sample.iloc[0]["question2"])
    show("Random pairs", sample, args.n)
    ranked = df.sort_values("score", ascending=False)
    show("Highest scores (these would be cache hits)", ranked, args.n)
    show("Highest-scoring non-duplicates (would be false hits)", ranked[~ranked["is_duplicate"].astype(bool)], args.n)
    show("Lowest-scoring duplicates (would be misses)", ranked[ranked["is_duplicate"] == 1].iloc[::-1], args.n)


if __name__ == "__main__":
    main()
