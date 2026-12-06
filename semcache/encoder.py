"""Frozen sentence encoder with an embedding cache shared by B1, B2 and B3.

Each distinct raw question is encoded once. Embeddings are kept in memory and,
if `cache_path` is given, saved to disk so later runs skip encoding entirely.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np

# Imports nothing from semcache.verifiers, to avoid a circular import.


def default_cache_path(model_name: str, root: str = "data/processed/emb") -> Path:
    """One cache file per encoder, e.g. data/processed/emb/msmarco-MiniLM-L6-cos-v5.joblib."""
    return Path(root) / f"{model_name.split('/')[-1]}.joblib"


class CachedEncoder:
    """Wraps a SentenceTransformer (or any object with the same `encode` API)."""

    def __init__(
        self,
        model_name: str,
        cache_path: str | Path | None = None,
        model=None,
        batch_size: int = 64,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.cache_path = Path(cache_path) if cache_path else None
        self.batch_size = batch_size
        self.device = device
        self._model = model          # injected in tests; otherwise loaded lazily
        self._index: dict[str, int] = {}
        self._emb = np.empty((0, 0), dtype=np.float32)
        self._dirty = False
        if self.cache_path and self.cache_path.exists():
            self._load_cache()

    # ------------------------------------------------------------------ model
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # heavy import, load lazily
            print(f"Loading encoder: {self.model_name}", flush=True)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._model.eval()
        return self._model

    @property
    def dim(self) -> int:
        if self._emb.size:
            return self._emb.shape[1]
        return self.model.get_sentence_embedding_dimension()

    # ------------------------------------------------------------------ cache
    def _load_cache(self) -> None:
        state = joblib.load(self.cache_path)
        if state["model_name"] != self.model_name:
            raise ValueError(f"{self.cache_path} was built with {state['model_name']}, "
                             f"not {self.model_name}")
        self._index = {t: i for i, t in enumerate(state["texts"])}
        self._emb = state["emb"]
        print(f"Loaded {len(self._index):,} cached embeddings from {self.cache_path}", flush=True)

    def save_cache(self) -> None:
        if not (self.cache_path and self._dirty):
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        texts = [None] * len(self._index)
        for t, i in self._index.items():
            texts[i] = t
        joblib.dump({"model_name": self.model_name, "texts": texts,
                     "emb": self._emb[:len(texts)].copy()},
                    self.cache_path)
        self._dirty = False
        print(f"Saved {len(texts):,} embeddings to {self.cache_path}", flush=True)

    def _add(self, texts: Iterable[str]) -> None:
        new = [t for t in dict.fromkeys(texts) if t not in self._index]
        if not new:
            return
        print(f"Encoding {len(new):,} new questions...", flush=True)
        emb = self.model.encode(
            new,
            batch_size=self.batch_size,
            normalize_embeddings=True,   # dot product = cosine similarity
            convert_to_numpy=True,
            show_progress_bar=len(new) > 10_000,
        ).astype(np.float32)
        start = len(self._index)
        end = start + len(new)
        if self._emb.size == 0:
            self._emb = np.empty((max(end, 1024), emb.shape[1]), dtype=np.float32)
        elif end > self._emb.shape[0]:      # grow geometrically: amortized O(1) per row
            grown = np.empty((max(end, 2 * self._emb.shape[0]), emb.shape[1]), dtype=np.float32)
            grown[:start] = self._emb[:start]
            self._emb = grown
        self._emb[start:end] = emb
        self._index.update({t: start + i for i, t in enumerate(new)})
        self._dirty = True
        if len(new) >= 1000:                # skip disk writes for tiny batches (e.g. E3)
            self.save_cache()

    # ------------------------------------------------------------------- API
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Unit-norm embeddings, one row per text (raw text, not normalized)."""
        texts = list(texts)
        self._add(texts)
        return self._emb[[self._index[t] for t in texts]]
