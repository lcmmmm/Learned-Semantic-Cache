"""Build the leakage-free train/val/test split and write it to data/processed/."""
import argparse
from pathlib import Path

from semcache.data import SPLITS, balanced_group_split, duplicate_clusters, load_pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/raw/questions.csv")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_pairs(args.input)
    df["split"], seed = balanced_group_split(df, seed=args.seed)
    clusters = duplicate_clusters(df)
    df["cluster1"] = df["norm1"].map(clusters)
    df["cluster2"] = df["norm2"].map(clusters)

    questions = {s: set(part["norm1"]) | set(part["norm2"]) for s, part in df.groupby("split")}
    assert not (questions["train"] & questions["val"] or questions["train"] & questions["test"]
                or questions["val"] & questions["test"]), "a question appears in two splits"

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(df)} pairs, {sum(map(len, questions.values()))} distinct questions, "
          f"{df['is_duplicate'].mean():.1%} positive; split seed {seed}")
    for s in SPLITS:
        part = df[df["split"] == s].drop(columns="split")
        part.to_csv(out / f"{s}.csv", index=False)
        print(f"{s:>5}: {len(part):7d} pairs ({len(part) / len(df):5.1%}), "
              f"{part['is_duplicate'].mean():5.1%} positive, {len(questions[s])} questions")


if __name__ == "__main__":
    main()
