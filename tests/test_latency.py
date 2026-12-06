"""Tests for E2 (scripts/latency.py) with fake encoders and a tiny cross-encoder."""
import zlib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("faiss")
transformers = pytest.importorskip("transformers")

from scripts.latency import (CosinePipeline, CrossEncoderPipeline, ExactMatchPipeline,
                             FeaturePipeline, build_cache, time_pipeline)
from semcache.encoder import CachedEncoder
from semcache.verifiers.baselines import LogisticRegressionVerifier
from semcache.verifiers.neural import load_cross_encoder, symmetric_proba

D = 8
CACHE = ["how do i learn python ?", "What is the capital of France?", "why is the sky blue ?",
         "best way to cook rice", "how to learn python fast", "is the sky blue at night ?"]
QUERIES = ["How do I learn Python?", "why is sky blue", "what is the best way to cook rice"]


class FakeModel:
    """SentenceTransformer stand-in: a seeded unit vector per lower-cased text."""

    def get_sentence_embedding_dimension(self):
        return D

    def encode(self, texts, **_):
        rows = []
        for t in texts:
            v = np.random.default_rng(zlib.crc32(t.lower().encode())).normal(size=D)
            rows.append(v / np.linalg.norm(v))
        return np.array(rows, dtype=np.float32)


@pytest.fixture
def cache():
    return build_cache(CACHE, FakeModel().encode(CACHE))


@pytest.fixture(scope="module")
def tiny_ce(tmp_path_factory):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    path = tmp_path_factory.mktemp("tiny_ce")
    words = sorted({w for t in CACHE + QUERIES for w in t.lower().replace("?", " ?").split()})
    (path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
                                              + words) + "\n")
    BertTokenizerFast(vocab_file=str(path / "vocab.txt")).save_pretrained(path)
    config = BertConfig(vocab_size=5 + len(words), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32,
                        max_position_embeddings=128, num_labels=1)
    BertForSequenceClassification(config).save_pretrained(path)
    return load_cross_encoder(path)


def nearest(q, k=1):
    model = FakeModel()
    sims = model.encode(CACHE) @ model.encode([q])[0]
    return [CACHE[i] for i in np.argsort(-sims)[:k]], np.sort(sims)[::-1][:k]


def test_exact_match_pipeline(cache):
    pipe = ExactMatchPipeline(cache)
    t = pipe.request("HOW do I learn   python?")       # same text after normalize()
    assert pipe.last[1] == 1.0 and t[2] == 0.0
    pipe.request("something not cached")
    assert pipe.last == (None, 0.0)


def test_cosine_pipeline_returns_top1(cache):
    pipe = CosinePipeline("b1", FakeModel(), cache)
    for q in QUERIES:
        times = pipe.request(q)
        cands, sims = nearest(q)
        assert pipe.last[0] == cands[0]
        assert pipe.last[1] == pytest.approx(float(sims[0]), abs=1e-5)
        assert all(x >= 0 for x in times)


def test_feature_pipeline_matches_verifier_score(cache):
    rng = np.random.default_rng(0)
    rows = [(CACHE[i], CACHE[j], int(i == j)) for i, j in rng.integers(0, len(CACHE), (60, 2))]
    df = pd.DataFrame(rows, columns=["question1", "question2", "is_duplicate"])
    b2 = LogisticRegressionVerifier(lambdas=(1e-3,),
                                    encoder=CachedEncoder("fake", model=FakeModel()))
    b2.fit(df, df)
    expected = {q: b2.score([q], nearest(q)[0])[0] for q in QUERIES}   # normal code path

    pipe = FeaturePipeline(b2, FakeModel(), cache)
    for q in QUERIES:
        pipe.request(q)
        assert pipe.last[0] == nearest(q)[0][0]
        assert pipe.last[1] == pytest.approx(expected[q], abs=1e-6)


def test_cross_encoder_pipeline_top1_and_topk(cache, tiny_ce):
    tok, model = tiny_ce
    for k in (1, 3):
        pipe = CrossEncoderPipeline("m2" if k == 1 else "m3", FakeModel(), cache, tok, model, k=k)
        for q in QUERIES:
            pipe.request(q)
            cands, _ = nearest(q, k)
            s = symmetric_proba(model, tok, [q] * k, cands)
            assert pipe.last[0] == cands[int(s.argmax())]
            assert pipe.last[1] == pytest.approx(float(s.max()), abs=1e-5)


def test_time_pipeline_row(cache):
    row = time_pipeline(CosinePipeline("b1", FakeModel(), cache), QUERIES, repeats=2, warmup=5)
    assert row["verifier"] == "b1" and row["n_requests"] == 2 * len(QUERIES)
    for key in ("encode_ms", "search_ms", "score_ms", "total_ms", "total_p90_ms"):
        assert row[key] >= 0
    assert row["total_p90_ms"] >= row["total_ms"]


def test_time_pipelines_interleaves_and_rotates():
    from scripts.latency import Pipeline, time_pipelines

    calls = []

    class Recorder(Pipeline):
        def __init__(self, name):
            self.name = name

        def request(self, q):
            calls.append(self.name)
            return 0.001, 0.0, 0.0

    pipes = [Recorder("a"), Recorder("b")]
    rows = time_pipelines(pipes, ["q1", "q2"], repeats=2, warmup=3)
    assert calls[:6] == ["a"] * 3 + ["b"] * 3                    # each warmed up on its own
    assert calls[6:] == ["a", "a", "b", "b", "b", "b", "a", "a"]  # rounds rotate the order
    assert [r["verifier"] for r in rows] == ["a", "b"]
    assert all(r["n_requests"] == 4 and r["total_ms"] == 1.0 for r in rows)


def test_main_interleaves_cache_sizes(tmp_path, monkeypatch):
    import semcache.encoder
    from scripts.latency import main

    real = semcache.encoder.CachedEncoder
    monkeypatch.setattr(semcache.encoder, "CachedEncoder",
                        lambda *a, **k: real("fake", model=FakeModel()))
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"question1": CACHE[:3], "question2": CACHE[3:], "is_duplicate": 0}) \
        .to_csv(data / "train.csv", index=False)
    pd.DataFrame({"question1": QUERIES[:2], "question2": [QUERIES[2], "what is love"],
                  "is_duplicate": 0}).to_csv(data / "test.csv", index=False)
    out = tmp_path / "latency.csv"
    main(["b0", "b1", "--data-dir", str(data), "--cache-sizes", "2", "0", "--n-queries", "3",
          "--repeats", "2", "--warmup", "1", "--out", str(out)])

    df = pd.read_csv(out)
    assert sorted(zip(df["verifier"], df["cache_size"])) == [("b0", 2), ("b0", 6),
                                                             ("b1", 2), ("b1", 6)]
    assert (df["n_requests"] == 6).all() and (df["threads"] == 1).all()
