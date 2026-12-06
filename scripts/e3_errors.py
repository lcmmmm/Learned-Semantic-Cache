"""E3 error analysis: sample false hits and misses of one simulation run for manual review.

A false hit reuses a cached question from another cluster. A miss is a request that
found no hit although an equivalent question (same cluster) was in the cache. It is a
retrieval miss if no equivalent is among the top k cached questions by cosine (the
candidates the verifier sees), and a verifier miss otherwise.

Writes <tag>_false_hits.csv and <tag>_misses.csv, each with an empty `label` column
(yes / no / unclear: do the two questions ask the same thing?) and a `note` column for
the manual review.

  python -m scripts.e3_errors results/e3/m3_k5_p0.9_seed0.csv --k 5
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", help="per-request records written by scripts/simulate.py")
    ap.add_argument("--k", type=int, default=1, help="candidates the verifier saw (M3: k)")
    ap.add_argument("--encoder", choices=("m1", "frozen"), default="m1",
                    help="retrieval encoder of the run (m1 for M1 and M3)")
    ap.add_argument("--m1", default="checkpoints/m1")
    ap.add_argument("--n", type=int, default=100, help="sample size of each kind")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/e3_errors")
    return ap.parse_args(argv)


def classify_misses(rec, emb, k: int):
    """One row per miss whose cluster was in the cache, with the cached equivalent that
    is closest to the request and its rank among all cached questions by cosine."""
    import numpy as np
    import pandas as pd

    hit = rec["hit"].to_numpy(bool)
    clusters = rec["cluster"].to_numpy()
    cached = np.flatnonzero(~hit)                # request of each cache row, in order
    cache_emb = emb[cached]
    rows_of = defaultdict(list)                  # cluster -> its cache rows
    out, size = [], 0                            # size: cache rows before request i
    for i, r in enumerate(rec.itertuples(index=False)):
        eq = rows_of.get(clusters[i], [])
        assert bool(eq) == bool(r.cluster_cached)
        if not hit[i] and eq:
            with np.errstate(all="ignore"):         # spurious Accelerate warnings
                s = cache_emb[:size] @ emb[i]
            best = eq[int(np.argmax(s[eq]))]
            rank = int((s > s[best]).sum()) + 1
            out.append({"position": i, "question": r.question,
                        "cached_equivalent": rec["question"].iat[cached[best]],
                        "equivalent_cosine": float(s[best]), "equivalent_rank": rank,
                        "candidate": r.candidate, "score": r.score,
                        "cause": "retrieval" if rank > k else "verifier"})
        if not hit[i]:
            rows_of[clusters[i]].append(size)
            size += 1
    return pd.DataFrame(out)


def main(argv=None) -> None:
    args = parse_args(argv)
    import numpy as np
    import pandas as pd

    rec = pd.read_csv(args.records, keep_default_na=False)
    rec["score"] = pd.to_numeric(rec["score"], errors="coerce")
    for col in ("hit", "correct", "cluster_cached"):
        rec[col] = rec[col].astype(str).eq("True")
    questions = rec["question"].tolist()

    if args.encoder == "m1":
        from semcache.verifiers.neural import FineTunedBiEncoder
        emb = FineTunedBiEncoder(args.m1).encoder.encode(questions)
    else:
        from semcache.encoder import CachedEncoder, default_cache_path
        from semcache.verifiers.base import ENCODER
        emb = CachedEncoder(ENCODER, cache_path=default_cache_path(ENCODER)).encode(questions)
    emb = np.asarray(emb, dtype=np.float32)

    false_hits = rec[rec["hit"] & ~rec["correct"]].reset_index()
    false_hits = false_hits.rename(columns={"index": "position",
                                            "cluster_cached": "equivalent_in_cache"})
    false_hits = false_hits[["position", "question", "candidate", "score",
                             "equivalent_in_cache"]]
    misses = classify_misses(rec, emb, args.k)

    n_fh, n_m = len(false_hits), len(misses)
    print(f"{n_fh:,} false hits; {false_hits['equivalent_in_cache'].sum():,} of them had an "
          f"equivalent question in the cache")
    print(f"{n_m:,} misses with an equivalent question in the cache: "
          f"{(misses['cause'] == 'retrieval').sum():,} retrieval (not in the top {args.k}), "
          f"{(misses['cause'] == 'verifier').sum():,} verifier")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = Path(args.records).stem
    for name, df in (("false_hits", false_hits), ("misses", misses)):
        sample = df.sample(min(args.n, len(df)), random_state=args.seed).sort_values("position")
        sample = sample.assign(label="", note="")
        sample.to_csv(out / f"{tag}_{name}.csv", index=False)
        print(f"Wrote {len(sample)} {name.replace('_', ' ')} to {out / f'{tag}_{name}.csv'}")


if __name__ == "__main__":
    main()
