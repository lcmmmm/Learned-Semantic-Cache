"""E3: cache simulation over a stream of test questions (proposal, Evaluation E3).

Distinct test questions arrive one at a time, in a random order, at a cache that
starts empty. For each request q the verifier picks a cached candidate q' and scores
it; the request is a hit if s(q, q') >= t, with t chosen on validation as in E1. A hit
is correct iff q and q' share a duplicate cluster; this is conservative, since
equivalent questions that no labelled pair links count as wrong. Misses are added to
the cache, so it holds every question that was answered by the LLM.

An `answer(i, cache)` function encodes how one verifier serves request i: it returns
(score, row) for the candidate q' = cache.texts[row], or None if there is none.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from semcache.index import CacheIndex

Answer = Callable[[int, CacheIndex], Optional[tuple]]


def request_stream(test: pd.DataFrame, seed: int = 0) -> tuple[list[str], np.ndarray]:
    """The distinct questions of `test` in a random order, and the cluster of each."""
    q = pd.concat([test["question1"], test["question2"]], ignore_index=True)
    c = pd.concat([test["cluster1"], test["cluster2"]], ignore_index=True)
    df = pd.DataFrame({"question": q, "cluster": c}).drop_duplicates("question")
    order = np.random.default_rng(seed).permutation(len(df))
    return df["question"].iloc[order].tolist(), df["cluster"].to_numpy()[order]


def simulate(questions: Sequence[str], clusters, answer: Answer, threshold: float,
             emb, log_every: int = 0) -> tuple[dict, pd.DataFrame]:
    """Replay `questions` in order; return the summary and one record per request.

    emb[i] is the embedding of questions[i] that the cache indexes for retrieval.
    """
    questions, clusters = list(questions), np.asarray(clusters)
    emb = np.asarray(emb, dtype=np.float32)
    cache = CacheIndex(emb.shape[1])
    cache_cluster: list = []                 # cluster of each cache row
    cached, seen = set(), set()              # clusters in the cache / in the stream so far
    records = []
    for i, q in enumerate(questions):
        c = clusters[i]
        out = answer(i, cache) if len(cache) else None
        score, row = out if out is not None else (np.nan, -1)
        hit = out is not None and score >= threshold
        records.append({
            "question": q, "cluster": c,
            "candidate": cache.texts[row] if row >= 0 else None,
            "candidate_cluster": cache_cluster[row] if row >= 0 else None,
            "score": score, "hit": hit, "correct": hit and cache_cluster[row] == c,
            "cluster_cached": c in cached,   # an equivalent question was in this cache
            "cluster_seen": c in seen,       # ... in the stream so far (oracle)
        })
        if not hit:
            cache.add([q], emb[i:i + 1])
            cache_cluster.append(c)
            cached.add(c)
        seen.add(c)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1:,}/{len(questions):,} requests, {len(cache):,} cached", flush=True)
    rec = pd.DataFrame(records)
    return summarize(rec), rec


def summarize(rec: pd.DataFrame) -> dict:
    """Hit, false-hit and saved-call rates, with the oracle ceiling."""
    n, hits, correct = len(rec), int(rec["hit"].sum()), int(rec["correct"].sum())
    return {
        "requests": n,
        "hits": hits,
        "wrong_hits": hits - correct,
        "hit_rate": hits / n,
        "false_hit_rate": (hits - correct) / hits if hits else float("nan"),
        "saved_call_rate": correct / n,
        # An oracle verifier reuses an answer whenever an equivalent question came before.
        "oracle_rate": float(rec["cluster_seen"].mean()),
        "cache_size": n - hits,
    }


# --------------------------------------------------------------- one verifier per answer
def exact_answer(questions: Sequence[str]) -> Answer:
    """B0: reuse a cached question with the same normalized text."""
    def answer(i, cache):
        row = cache.lookup(questions[i])
        return None if row is None else (1.0, row)
    return answer


def cosine_answer(emb) -> Answer:
    """B1 / M1: the nearest cached question, scored by its cosine."""
    emb = np.asarray(emb, dtype=np.float32)

    def answer(i, cache):
        s, ids = cache.search(emb[i:i + 1], 1)
        return float(s[0]), int(ids[0])
    return answer


def pair_answer(verifier, questions: Sequence[str], emb) -> Answer:
    """B2 / B3 / M2: the nearest cached question by emb, scored by verifier.score."""
    emb = np.asarray(emb, dtype=np.float32)

    def answer(i, cache):
        _, ids = cache.search(emb[i:i + 1], 1)
        row = int(ids[0])
        return float(verifier.score([questions[i]], [cache.texts[row]])[0]), row
    return answer


def rerank_answer(m3, questions: Sequence[str], emb, k: int) -> Answer:
    """M3: RetrieveRerank.answer, with the stream's M1 embeddings already computed."""
    emb = np.asarray(emb, dtype=np.float32)

    def answer(i, cache):
        out = m3.answer(questions[i], cache, k=k, emb=emb[i:i + 1])
        return out["score"], out["row"]
    return answer
