"""Neural verifiers M1-M3. Train M1 and M2 on a GPU (scripts/train_m1.py, train_m2.py),
then load the saved checkpoints here for evaluation."""
from __future__ import annotations

import contextlib
import hashlib
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from semcache.encoder import CachedEncoder, default_cache_path
from semcache.verifiers.base import Verifier
from semcache.verifiers.baselines import CosineThreshold


class FineTunedBiEncoder(CosineThreshold):
    """M1: the encoder fine-tuned with InfoNCE, Eq. (3); keeps the cosine rule of B1."""

    name = "m1"

    def __init__(self, checkpoint: str | Path = "checkpoints/m1",
                 encoder: CachedEncoder | None = None) -> None:
        self.load(checkpoint)
        self._encoder = encoder

    def load(self, path: str | Path) -> None:
        """Use the checkpoint folder saved by scripts/train_m1.py."""
        self.checkpoint = Path(path)
        self._encoder = None

    @property
    def encoder(self) -> CachedEncoder:
        if self._encoder is None:
            weights = self.checkpoint / "model.safetensors"
            if not weights.exists():
                raise FileNotFoundError(f"No M1 checkpoint at {self.checkpoint}; "
                                        "train one with scripts/train_m1.py.")
            # The embedding cache is named after a hash of the weights, so a model
            # retrained into the same folder never reads stale embeddings.
            name = f"m1-{hashlib.sha1(weights.read_bytes()).hexdigest()[:10]}"
            self._encoder = CachedEncoder(name, cache_path=default_cache_path(name),
                                          model=self._build_model())
        return self._encoder

    def _build_model(self):
        """BERT -> mean pooling -> unit norm, as in the base encoder and train_m1.py.

        Built from parts rather than SentenceTransformer(checkpoint), because the module
        files a checkpoint lists depend on the sentence-transformers version that saved
        it (Colab installs a newer one than the local environment)."""
        import json
        from sentence_transformers import SentenceTransformer, models   # heavy import

        history = self.checkpoint / "train_history.json"
        max_length = (json.loads(history.read_text())["args"].get("max_length", 128)
                      if history.exists() else 128)
        bert = models.Transformer(str(self.checkpoint), max_seq_length=max_length)
        dim = (bert.get_embedding_dimension() if hasattr(bert, "get_embedding_dimension")
               else bert.get_word_embedding_dimension())    # renamed in newer versions
        pool = models.Pooling(dim, "mean")
        return SentenceTransformer(modules=[bert, pool, models.Normalize()], device="cpu")


# ---------------------------------------------------------------------------
# M2: cross-encoder. Uses Hugging Face transformers directly (not the
# sentence-transformers CrossEncoder wrapper, whose training API changed in v4),
# so training and inference share one code path. A checkpoint saved by
# scripts/train_m2.py is a standard transformers folder.
# ---------------------------------------------------------------------------
def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def fp16_autocast(enabled: bool):
    """CUDA fp16 autocast when enabled; otherwise a no-op context (plain fp32)."""
    return torch.autocast(device_type="cuda", dtype=torch.float16) if enabled \
        else contextlib.nullcontext()


def load_cross_encoder(path: str | Path, device: str = "cpu"):
    """Return (tokenizer, model) with a single-logit head on BERT's pooled [CLS] vector.

    Loading a plain encoder such as msmarco-MiniLM-L6-cos-v5 adds a freshly
    initialized head (transformers warns about this; that is expected).
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForSequenceClassification.from_pretrained(str(path), num_labels=1)
    return tokenizer, model.to(device)


def pair_proba(model, tokenizer, a: Sequence[str], b: Sequence[str],
               batch_size: int = 64, max_length: int = 128, device: str = "cpu",
               amp: bool = False, progress: bool = False) -> np.ndarray:
    """sigma(logit) for each ordered pair (a_i, b_i), input order [CLS] a [SEP] b [SEP].

    Pairs are batched in order of length to reduce padding (much faster on CPU);
    results are returned in the original order.
    """
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("a and b must have the same length.")
    out = np.empty(len(a), dtype=np.float32)
    if not a:
        return out
    order = np.argsort([len(x) + len(y) for x, y in zip(a, b)], kind="stable")
    n_batches = -(-len(a) // batch_size)
    was_training = model.training
    model.eval()
    with torch.inference_mode(), fp16_autocast(amp):
        for i, start in enumerate(range(0, len(a), batch_size), start=1):
            idx = order[start:start + batch_size]
            enc = tokenizer([a[j] for j in idx], [b[j] for j in idx], padding=True,
                            truncation=True, max_length=max_length,
                            return_tensors="pt").to(device)
            logits = model(**enc).logits.squeeze(-1).float()
            out[idx] = torch.sigmoid(logits).cpu().numpy()
            if progress and (i % max(1, n_batches // 20) == 0 or i == n_batches):
                print(f"  Scored {min(start + batch_size, len(a)):,}/{len(a):,} pairs",
                      flush=True)
    model.train(was_training)
    return out


def symmetric_proba(model, tokenizer, q1: Sequence[str], q2: Sequence[str],
                    **kwargs) -> np.ndarray:
    """s(q, q') = [p(q, q') + p(q', q)] / 2, so the score is symmetric (proposal, M2)."""
    q1, q2 = list(q1), list(q2)
    if len(q1) != len(q2):
        raise ValueError("q1 and q2 must have the same length.")
    p = pair_proba(model, tokenizer, q1 + q2, q2 + q1, **kwargs)
    n = len(q1)
    return (p[:n] + p[n:]) / 2


class CrossEncoderVerifier(Verifier):
    """M2: cross-encoder, p = sigmoid(w^T tanh(W_p h_[CLS] + b_p) + b), averaged over
    both input orders; (W_p, b_p) is BERT's pretrained pooler, fine-tuned with the rest."""

    name = "m2"

    def __init__(self, checkpoint: str = "checkpoints/m2", batch_size: int = 64,
                 max_length: int = 128, device: str | None = None) -> None:
        self.checkpoint = str(checkpoint)
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self._tokenizer = None
        self._model = None

    def load(self, path) -> None:
        """Use the checkpoint folder at `path` (loaded lazily on the first score)."""
        self.checkpoint = str(path)
        self._tokenizer = self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            if not (Path(self.checkpoint) / "config.json").exists():
                raise FileNotFoundError(
                    f"No M2 checkpoint at {self.checkpoint} (config.json missing). Download "
                    "MyDrive/semcache/checkpoints/m2 from Google Drive and unzip it there, "
                    "or pass --load-model <folder>.")
            self.device = self.device or default_device()
            print(f"Loading M2 from {self.checkpoint} on {self.device}", flush=True)
            self._tokenizer, self._model = load_cross_encoder(self.checkpoint, self.device)
            self._model.eval()

    def score(self, q1, q2) -> np.ndarray:
        q1, q2 = list(q1), list(q2)
        if len(q1) != len(q2):
            raise ValueError("q1 and q2 must have the same length.")
        if not q1:
            return np.empty(0, dtype=float)
        self._ensure_loaded()
        return symmetric_proba(self._model, self._tokenizer, q1, q2,
                               batch_size=self.batch_size, max_length=self.max_length,
                               device=self.device, progress=len(q1) > 10_000).astype(float)


class RetrieveRerank(Verifier):
    """M3: M1 retrieves the top-k cached candidates, M2 rescores them."""

    name = "m3"

    def __init__(self, k: int = 5, m1: str | Path = "checkpoints/m1",
                 m2: str | Path = "checkpoints/m2") -> None:
        self.k = k
        self.m1 = FineTunedBiEncoder(m1)
        self.m2 = CrossEncoderVerifier(m2)

    def score(self, q1, q2) -> np.ndarray:
        """On a labelled pair there is nothing to retrieve, so M3 scores like M2; the two
        differ only in the cache (E2, E3), where M1 supplies k candidates."""
        return self.m2.score(q1, q2)

    def answer(self, query: str, index, k: int | None = None, emb=None) -> dict:
        """Serve one request; shared by E2 (latency) and E3 (simulation).

        Encode `query` with M1, retrieve the top k cached questions from `index`
        (a semcache.index.CacheIndex of M1 embeddings), rescore them with M2, and return
            {"score": float, "candidate": str, "row": int,
             "t_encode": float, "t_search": float, "t_score": float}
        where score, candidate and its cache row belong to the best-scoring candidate,
        and the times are seconds measured with time.perf_counter(). `emb`, the query's
        M1 embedding of shape (1, d), skips the encoding when it is already known (E3
        encodes the whole stream at once).
        """
        k = k or self.k
        t0 = time.perf_counter()
        if emb is None:
            emb = self.m1.encoder.model.encode([query], batch_size=1, normalize_embeddings=True,
                                               convert_to_numpy=True, show_progress_bar=False)
        t1 = time.perf_counter()
        _, ids = index.search(emb, k)
        t2 = time.perf_counter()
        cands = [index.texts[i] for i in ids]
        s = self.m2.score([query] * len(cands), cands)     # one batch of 2k sequences
        best = int(np.argmax(s))
        t3 = time.perf_counter()
        return {"score": float(s[best]), "candidate": cands[best], "row": int(ids[best]),
                "t_encode": t1 - t0, "t_search": t2 - t1, "t_score": t3 - t2}
