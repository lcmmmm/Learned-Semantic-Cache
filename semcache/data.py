"""Load Quora Question Pairs and build the leakage-free group split.

Split design (proposal, Data section):
  * A question is identified by its normalized text, because the provided qids
    are inconsistent (the same text appears under several qids). Normalization
    only removes case and spacing differences: removing punctuation would merge
    different questions such as "C++" and "C#", or "O+" and "O-".
  * Connected components over ALL labelled pairs are the split units, so no
    question appears in two splits and no pair is dropped.
  * The largest component goes to train; the others are assigned 80/10/10, and
    the seed is advanced until split sizes and positive rates match the totals.
  * Equivalence clusters, used to judge cache hits, come from duplicate pairs only.
"""
from __future__ import annotations

import random
import re
from itertools import chain
from typing import Hashable, Iterable

import pandas as pd

_SPACE_BEFORE_PUNCT = re.compile(r"\s+([?.!,;:])")

SPLITS = ("train", "val", "test")


def normalize(text: str) -> str:
    """Lower-case, collapse whitespace, drop spaces before punctuation."""
    return _SPACE_BEFORE_PUNCT.sub(r"\1", " ".join(text.lower().split()))


def load_pairs(path: str) -> pd.DataFrame:
    """Read questions.csv, drop pairs with a missing question, add normalized text."""
    # keep_default_na=False keeps questions such as "NA" or "null" as text.
    df = pd.read_csv(path, usecols=["question1", "question2", "is_duplicate"],
                     dtype={"question1": str, "question2": str, "is_duplicate": int},
                     keep_default_na=False)
    df["norm1"] = df["question1"].map(normalize)
    df["norm2"] = df["question2"].map(normalize)
    keep = df["norm1"].str.contains(r"\w") & df["norm2"].str.contains(r"\w")
    return df[keep].reset_index(drop=True)


class UnionFind:
    """Disjoint sets with union by size and path halving [Tarjan 1975]."""

    def __init__(self) -> None:
        self.parent: dict = {}
        self.size: dict = {}

    def find(self, x: Hashable) -> Hashable:
        if x not in self.parent:
            self.parent[x], self.size[x] = x, 1
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: Hashable, b: Hashable) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def components(nodes: Iterable[Hashable], edges: Iterable[tuple]) -> dict:
    """Map each node to an integer component id, numbered by first appearance."""
    uf = UnionFind()
    for a, b in edges:
        uf.union(a, b)
    ids: dict = {}
    out: dict = {}
    for x in nodes:
        if x not in out:
            out[x] = ids.setdefault(uf.find(x), len(ids))
    return out


def _nodes(df: pd.DataFrame) -> Iterable[str]:
    return chain.from_iterable(zip(df["norm1"], df["norm2"]))


def pair_components(df: pd.DataFrame) -> pd.Series:
    """Connected component of every pair, over the graph of ALL labelled pairs."""
    comp = components(_nodes(df), zip(df["norm1"], df["norm2"]))
    return df["norm1"].map(comp)


def group_split(df: pd.DataFrame, seed: int = 0, weights: tuple = (0.8, 0.1, 0.1),
                comp: pd.Series | None = None) -> pd.Series:
    """Assign every pair to train/val/test by the connected component it lies in."""
    comp = pair_components(df) if comp is None else comp
    sizes = comp.value_counts()
    largest = sizes.idxmax()
    rng = random.Random(seed)
    split_of = {c: "train" if c == largest else rng.choices(SPLITS, weights=weights)[0]
                for c in sorted(sizes.index)}
    return comp.map(split_of)


def duplicate_clusters(df: pd.DataFrame) -> dict:
    """Map each normalized question to its equivalence cluster (duplicate pairs only)."""
    pos = df[df["is_duplicate"] == 1]
    return components(_nodes(df), zip(pos["norm1"], pos["norm2"]))


def is_balanced(df: pd.DataFrame, split: pd.Series, weights: tuple = (0.8, 0.1, 0.1),
                tol: float = 0.01) -> bool:
    """True if every split's share of pairs and positive rate are within tol of the targets."""
    overall = df["is_duplicate"].mean()
    return all(abs((split == s).mean() - w) <= tol
               and abs(df.loc[split == s, "is_duplicate"].mean() - overall) <= tol
               for s, w in zip(SPLITS, weights))


def balanced_group_split(df: pd.DataFrame, seed: int = 0, max_tries: int = 1000) -> tuple:
    """group_split with the first seed >= `seed` that is_balanced; returns (split, seed)."""
    comp = pair_components(df)
    for s in range(seed, seed + max_tries):
        split = group_split(df, seed=s, comp=comp)
        if is_balanced(df, split):
            return split, s
    raise RuntimeError("no balanced split found; increase max_tries or tol")
