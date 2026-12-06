"""E2: per-query latency at batch size 1 on a fixed CPU (run locally, not on Colab).

For each verifier, every request q goes through three timed stages:
  encode  embed q with the live encoder (B0: normalize the text)
  search  exact nearest-neighbour search in a FAISS IndexFlatIP over the cache
          (B0: set lookup on normalized text); top 1, or top k for M3
  score   s(q, q') for the retrieved candidate(s); B1 and M1 read the cosine
          that the search already returned
The cache holds the distinct training questions (or a random subset, --cache-size);
requests are distinct test questions, which never occur in the cache. Every verifier is
warmed up first; then the verifiers are timed in interleaved rounds (each round runs all
queries through every verifier, in a rotated order), so a change in CPU speed during the
run affects all verifiers alike. Medians and 90th percentiles are appended to --out.

  python -m scripts.latency                      # all verifiers whose checkpoints exist
  python -m scripts.latency b1 b2 m2 --threads 4 --cache-size 100000
  python -m scripts.latency b1 m2 --cache-sizes 10000 100000 0   # sizes interleaved
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from semcache.index import CacheIndex, build_cache

ALL = ("b0", "b1", "b2", "b3", "m1", "m2", "m3")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("verifiers", nargs="*", metavar="verifier",
                    help=f"any of {', '.join(ALL)} (default: all)")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads (default 1)")
    ap.add_argument("--cache-size", type=int, default=0,
                    help="cached training questions; 0 = all (default)")
    ap.add_argument("--cache-sizes", type=int, nargs="+", default=None, metavar="N",
                    help="several cache sizes timed interleaved in one run, e.g. "
                         "10000 100000 0 (0 = all); overrides --cache-size")
    ap.add_argument("--n-queries", type=int, default=200, help="distinct test questions")
    ap.add_argument("--repeats", type=int, default=3, help="timed runs per query")
    ap.add_argument("--warmup", type=int, default=100,
                    help="untimed requests per verifier before timing (default 100)")
    ap.add_argument("--k", type=int, default=5, help="candidates for M3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--b2", default="checkpoints/b2.joblib")
    ap.add_argument("--b3", default="checkpoints/b3.pt")
    ap.add_argument("--m1", default="checkpoints/m1")
    ap.add_argument("--m2", default="checkpoints/m2")
    ap.add_argument("--out", default="results/latency.csv")
    args = ap.parse_args(argv)
    bad = [v for v in args.verifiers if v not in ALL]
    if bad:
        ap.error(f"unknown verifier(s) {', '.join(bad)}; choose from {', '.join(ALL)}")
    args.verifiers = args.verifiers or list(ALL)
    return args


# --------------------------------------------------------------------------- cache
# CacheIndex lives in semcache/index.py, shared with the cache simulation (E3).


def encode_one(model, q: str):
    """Live encoding of one request (batch size 1), unit norm, shape (1, d)."""
    return model.encode([q], batch_size=1, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype("float32")


class FixedEmbeddings:
    """Stands in for CachedEncoder inside B2/B3 so they score with the embeddings
    computed in this request rather than reading the on-disk cache."""

    def __init__(self) -> None:
        self.table: dict = {}

    @property
    def dim(self) -> int:
        return len(next(iter(self.table.values())))

    def encode(self, texts):
        import numpy as np
        return np.stack([self.table[t] for t in texts])


# ----------------------------------------------------------------------- pipelines
class Pipeline:
    """One verifier as served: request(q) -> (t_encode, t_search, t_score) in seconds."""

    name = "?"
    note = ""
    last = None   # (candidate, score) of the latest request, for checks and tests

    def request(self, q: str) -> tuple:
        raise NotImplementedError


class ExactMatchPipeline(Pipeline):
    name = "b0"

    def __init__(self, cache: CacheIndex) -> None:
        from semcache.data import normalize
        self.cache, self.normalize = cache, normalize

    def request(self, q):
        t0 = time.perf_counter()
        key = self.normalize(q)
        t1 = time.perf_counter()
        hit = key in self.cache.normalized
        t2 = time.perf_counter()
        self.last = (q if hit else None, float(hit))
        return t1 - t0, t2 - t1, 0.0


class CosinePipeline(Pipeline):
    """B1 (frozen encoder) or M1 (fine-tuned encoder): s = cosine of the top-1 neighbour."""

    def __init__(self, name: str, model, cache: CacheIndex, note: str = "") -> None:
        self.name, self.model, self.cache, self.note = name, model, cache, note

    def request(self, q):
        t0 = time.perf_counter()
        u = encode_one(self.model, q)
        t1 = time.perf_counter()
        scores, ids = self.cache.search(u, 1)
        t2 = time.perf_counter()
        s = float(scores[0])
        t3 = time.perf_counter()
        self.last = (self.cache.texts[ids[0]], s)
        return t1 - t0, t2 - t1, t3 - t2


class FeaturePipeline(Pipeline):
    """B2/B3: pair features from the request's embeddings, then the fitted classifier."""

    def __init__(self, verifier, model, cache: CacheIndex) -> None:
        self.name, self.verifier, self.model, self.cache = verifier.name, verifier, model, cache
        self.shim = FixedEmbeddings()
        verifier._encoder = self.shim

    def request(self, q):
        t0 = time.perf_counter()
        u = encode_one(self.model, q)
        t1 = time.perf_counter()
        _scores, ids = self.cache.search(u, 1)
        t2 = time.perf_counter()
        cand = self.cache.texts[ids[0]]
        self.shim.table = {q: u[0], cand: self.cache.emb[ids[0]]}
        s = self.verifier.score([q], [cand])
        t3 = time.perf_counter()
        self.last = (cand, float(s[0]))
        return t1 - t0, t2 - t1, t3 - t2


class CrossEncoderPipeline(Pipeline):
    """M2 alone: retrieve the top k (k = 1) with the frozen encoder, then the
    cross-encoder scores all k candidates in both orders in one batch of 2k."""

    def __init__(self, name: str, model, cache: CacheIndex, tokenizer, ce_model,
                 k: int = 1, note: str = "") -> None:
        self.name, self.model, self.cache, self.k, self.note = name, model, cache, k, note
        self.tokenizer, self.ce_model = tokenizer, ce_model

    def request(self, q):
        from semcache.verifiers.neural import symmetric_proba
        t0 = time.perf_counter()
        u = encode_one(self.model, q)
        t1 = time.perf_counter()
        _scores, ids = self.cache.search(u, self.k)
        t2 = time.perf_counter()
        cands = [self.cache.texts[i] for i in ids]
        s = symmetric_proba(self.ce_model, self.tokenizer, [q] * len(cands), cands,
                            batch_size=2 * len(cands), device="cpu")
        best = int(s.argmax())
        t3 = time.perf_counter()
        self.last = (cands[best], float(s[best]))
        return t1 - t0, t2 - t1, t3 - t2


class AnswerPipeline(Pipeline):
    """M3 as implemented in RetrieveRerank.answer(); it reports its own stage times."""

    name = "m3"

    def __init__(self, m3, cache: CacheIndex, k: int) -> None:
        self.m3, self.cache, self.k = m3, cache, k

    def request(self, q):
        out = self.m3.answer(q, self.cache, k=self.k)
        self.last = (out["candidate"], float(out["score"]))
        return out["t_encode"], out["t_search"], out["t_score"]


# ------------------------------------------------------------------------- runner
def summarize(pipe: Pipeline, times) -> dict:
    """Median of each stage and median / p90 of the total, in milliseconds."""
    import numpy as np

    t = np.asarray(times) * 1000.0
    total = t.sum(axis=1)
    row = {"verifier": pipe.name, "note": pipe.note, "n_requests": len(t)}
    for j, stage in enumerate(("encode", "search", "score")):
        row[f"{stage}_ms"] = float(np.median(t[:, j]))
    row["total_ms"] = float(np.median(total))
    row["total_p90_ms"] = float(np.percentile(total, 90))
    return row


def time_pipelines(pipes, queries, repeats: int, warmup: int, log=print) -> list:
    """Warm up every pipeline, then time them in interleaved, rotated rounds."""
    for pipe in pipes:
        for q in (queries * (warmup // max(len(queries), 1) + 1))[:warmup]:
            pipe.request(q)
    times = {id(p): [] for p in pipes}
    for rnd in range(repeats):
        shift = rnd % len(pipes)
        for pipe in pipes[shift:] + pipes[:shift]:
            times[id(pipe)].extend(pipe.request(q) for q in queries)
        log(f"  round {rnd + 1}/{repeats} done")
    return [summarize(p, times[id(p)]) for p in pipes]


def time_pipeline(pipe: Pipeline, queries, repeats: int, warmup: int) -> dict:
    return time_pipelines([pipe], queries, repeats, warmup, log=lambda _: None)[0]


def main(argv=None) -> None:
    args = parse_args(argv)
    # Fix the thread count before numpy / torch / faiss start their thread pools.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(args.threads)

    import platform

    import faiss
    import numpy as np
    import pandas as pd
    import torch

    from semcache.encoder import CachedEncoder, default_cache_path
    from semcache.verifiers.base import ENCODER

    torch.set_num_threads(args.threads)
    faiss.omp_set_num_threads(args.threads)
    train = pd.read_csv(f"{args.data_dir}/train.csv", keep_default_na=False)
    test = pd.read_csv(f"{args.data_dir}/test.csv", keep_default_na=False)
    all_texts = list(dict.fromkeys(train["question1"].tolist() + train["question2"].tolist()))
    test_texts = list(dict.fromkeys(test["question1"].tolist() + test["question2"].tolist()))
    # Queries come from their own generator, so they are the same for every cache size.
    queries = [test_texts[i] for i in np.random.default_rng(args.seed).choice(
        len(test_texts), args.n_queries, replace=False)]
    # Nested subsets: a smaller cache is a prefix of one random order of all questions.
    order = np.random.default_rng(args.seed + 1).permutation(len(all_texts))
    sizes = args.cache_sizes or [args.cache_size]
    sizes = list(dict.fromkeys(n if 0 < n < len(all_texts) else len(all_texts) for n in sizes))

    def subset(n: int) -> list:
        return all_texts if n == len(all_texts) else [all_texts[i] for i in np.sort(order[:n])]

    print(f"Cache size(s): {', '.join(f'{n:,}' for n in sizes)} training questions; "
          f"{len(queries)} test queries x {args.repeats} repeats; {args.threads} thread(s)",
          flush=True)

    frozen = CachedEncoder(ENCODER, cache_path=default_cache_path(ENCODER))
    caches: dict = {}

    def frozen_cache(n: int) -> CacheIndex:
        if ("frozen", n) not in caches:
            texts = subset(n)
            caches[("frozen", n)] = build_cache(texts, frozen.encode(texts))
            frozen.save_cache()
        return caches[("frozen", n)]

    def m1_parts(n: int):
        """(live M1 encoder, cache index of M1 embeddings), or None if no checkpoint."""
        if not (Path(args.m1) / "config.json").exists():
            return None
        if "m1" not in caches:
            # Loaded as in E1: works across sentence-transformers versions, and the
            # embedding cache is named after the weights.
            from semcache.verifiers.neural import FineTunedBiEncoder
            enc = FineTunedBiEncoder(args.m1).encoder
            caches["m1"] = (enc.model, enc)
        if ("m1", n) not in caches:
            model, enc = caches["m1"]
            texts = subset(n)
            caches[("m1", n)] = (model, build_cache(texts, enc.encode(texts)))
            enc.save_cache()
        return caches[("m1", n)]

    def m2_parts():
        if not (Path(args.m2) / "config.json").exists():
            return None
        if "m2" not in caches:
            from semcache.verifiers.neural import load_cross_encoder
            tok, model = load_cross_encoder(args.m2, "cpu")
            caches["m2"] = (tok, model.eval())
        return caches["m2"]

    def build(name: str, n: int):
        if name == "b0":
            return ExactMatchPipeline(frozen_cache(n))
        if name == "b1":
            return CosinePipeline("b1", frozen.model, frozen_cache(n))
        if name in ("b2", "b3"):
            path = args.b2 if name == "b2" else args.b3
            if not Path(path).exists():
                return f"no checkpoint at {path}"
            from semcache.verifiers import VERIFIERS
            verifier = VERIFIERS[name]()
            verifier.load(path)
            return FeaturePipeline(verifier, frozen.model, frozen_cache(n))
        if name == "m1":
            parts = m1_parts(n)
            return CosinePipeline("m1", *parts) if parts else f"no checkpoint at {args.m1}"
        if name == "m2":
            ce = m2_parts()
            if not ce:
                return f"no checkpoint at {args.m2}"
            return CrossEncoderPipeline("m2", frozen.model, frozen_cache(n), *ce, k=1)
        if name == "m3":
            from semcache.verifiers.neural import RetrieveRerank
            m1 = m1_parts(n)
            if not m1:
                return f"no checkpoint at {args.m1}"
            if not m2_parts():
                return f"no checkpoint at {args.m2}"
            m3 = RetrieveRerank(k=args.k, m1=args.m1, m2=args.m2)
            return AnswerPipeline(m3, m1[1], args.k)
        raise ValueError(name)

    pipes = []
    for n in sizes:
        for name in args.verifiers:
            pipe = build(name, n)
            if isinstance(pipe, str):
                print(f"{name}: skipped ({pipe})", flush=True)
            else:
                pipe.cache_size = n
                pipes.append(pipe)
    if not pipes:
        return
    label = (lambda p: f"{p.name}@{p.cache_size:,}") if len(sizes) > 1 else (lambda p: p.name)
    print(f"Warming up and timing {', '.join(label(p) for p in pipes)} "
          f"in {args.repeats} interleaved rounds...", flush=True)
    rows = time_pipelines(pipes, queries, args.repeats, args.warmup,
                          log=lambda m: print(m, flush=True))

    for row, pipe in zip(rows, pipes):
        row["cache_size"] = pipe.cache_size
    env = {"threads": args.threads, "k": args.k,
           "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
           "torch": torch.__version__, "faiss": faiss.__version__,
           "date": time.strftime("%Y-%m-%d %H:%M")}
    df = pd.DataFrame([{**r, **env} for r in rows])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        df = pd.concat([pd.read_csv(out), df], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"\nAppended {len(rows)} row(s) to {out}")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
