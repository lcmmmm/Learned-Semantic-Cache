"""The cache of answered questions, shared by E2 (scripts/latency.py) and E3 (simulate.py)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from semcache.data import normalize


class CacheIndex:
    """Cached questions, their unit-norm embeddings and an exact inner-product search.

    The embeddings have unit norm, so the inner product is the cosine. Search is exact
    either way: with use_faiss, a FAISS IndexFlatIP (E2 times the real index); without,
    a numpy product over the stored embeddings (E3). On macOS, faiss and torch each ship
    their own OpenMP runtime, and a process that starts both aborts (OMP Error #15); E3
    runs torch models next to the cache, so it uses numpy.
    This is the `index` argument of RetrieveRerank.answer(query, index, k).
    """

    def __init__(self, dim: int, use_faiss: bool = False) -> None:
        self.texts: list[str] = []
        self.normalized: dict[str, int] = {}    # normalize(text) -> first row with it (B0)
        self.faiss_index = None
        if use_faiss:
            import faiss
            self.faiss_index = faiss.IndexFlatIP(dim)
        self._emb = np.empty((0, dim), dtype=np.float32)

    @classmethod
    def build(cls, texts: Sequence[str], emb, use_faiss: bool = False) -> CacheIndex:
        emb = np.asarray(emb, dtype=np.float32)
        cache = cls(emb.shape[1], use_faiss)
        cache.add(texts, emb)
        return cache

    def __len__(self) -> int:
        return len(self.texts)

    @property
    def emb(self) -> np.ndarray:
        """(n, d) embeddings of the cached questions, row i for texts[i]."""
        return self._emb[:len(self.texts)]

    def add(self, texts: Sequence[str], emb) -> None:
        """Append questions with their unit-norm embeddings (one row each)."""
        texts = list(texts)
        emb = np.ascontiguousarray(np.asarray(emb, dtype=np.float32).reshape(len(texts), -1))
        n, m = len(self.texts), len(texts)
        if n + m > len(self._emb):          # grow geometrically, so adding one at a time is cheap
            grown = np.empty((max(2 * len(self._emb), n + m, 1024), emb.shape[1]), np.float32)
            grown[:n] = self._emb[:n]
            self._emb = grown
        self._emb[n:n + m] = emb
        if self.faiss_index is not None:
            self.faiss_index.add(emb)
        for row, text in enumerate(texts, start=n):
            self.texts.append(text)
            self.normalized.setdefault(normalize(text), row)

    def search(self, u, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Top-k (cosines, row ids) for one query embedding u of shape (1, d), best first;
        fewer than k when the cache holds fewer questions."""
        k = min(k, len(self.texts))
        if k == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
        u = np.ascontiguousarray(np.asarray(u, dtype=np.float32).reshape(1, -1))
        if self.faiss_index is not None:
            scores, ids = self.faiss_index.search(u, k)
            return scores[0], ids[0]
        # numpy 2.0 with Apple Accelerate raises spurious floating-point warnings in matmul;
        # the products are finite and exact to float32 rounding.
        with np.errstate(all="ignore"):
            s = self.emb @ u[0]
        ids = np.argpartition(-s, k - 1)[:k] if k < len(s) else np.arange(len(s))
        ids = ids[np.argsort(-s[ids], kind="stable")]
        return s[ids], ids.astype(np.int64)

    def lookup(self, text: str) -> int | None:
        """Row of a cached question with the same normalized text (B0), or None."""
        return self.normalized.get(normalize(text))


def build_cache(texts: Sequence[str], emb) -> CacheIndex:
    """The FAISS-backed cache that E2 (scripts/latency.py) times."""
    return CacheIndex.build(texts, emb, use_faiss=True)
