"""Tests for E3: the cache index, the simulation loop, and M3's answer()."""
import numpy as np
import pandas as pd
import pytest

from semcache.index import CacheIndex
from semcache.simulate import (cosine_answer, exact_answer, pair_answer, request_stream,
                               rerank_answer, simulate)


def unit(*rows):
    x = np.asarray(rows, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# --------------------------------------------------------------------------- CacheIndex
def test_cache_index_add_matches_build():
    rng = np.random.default_rng(0)
    emb = unit(*rng.normal(size=(1500, 4)))         # more rows than the first allocation
    texts = [f"q{i}" for i in range(len(emb))]
    built = CacheIndex.build(texts, emb)
    grown = CacheIndex(4)
    for t, e in zip(texts, emb):
        grown.add([t], e[None])
    assert len(grown) == len(built) == 1500 and grown.texts == texts
    np.testing.assert_array_equal(grown.emb, emb)
    u = unit(rng.normal(size=4))
    for a, b in zip(built.search(u, 3), grown.search(u, 3)):
        np.testing.assert_allclose(a, b, rtol=1e-6)
    scores, ids = built.search(u, 10)                       # exact top 10, best first
    np.testing.assert_array_equal(ids, np.argsort(-(emb @ u[0]), kind="stable")[:10])
    np.testing.assert_allclose(scores, emb[ids] @ u[0], rtol=1e-6)
    assert built.search(u, 1)[1][0] == ids[0]


def test_cache_index_search_and_lookup():
    cache = CacheIndex(2)
    assert [len(x) for x in cache.search(unit([1, 0]), 5)] == [0, 0]
    cache.add(["How do I learn   Python ?", "why is the sky blue"], unit([1, 0], [0, 1]))
    scores, ids = cache.search(unit([1, 0.1]), 5)    # k larger than the cache
    assert list(ids) == [0, 1] and scores[0] > scores[1]
    assert cache.lookup("how do i learn python?") == 0
    assert cache.lookup("how do i learn java?") is None


# ------------------------------------------------------------------------ the stream
def test_request_stream_is_distinct_and_keeps_clusters():
    test = pd.DataFrame({"question1": ["a", "b", "c", "a"], "question2": ["b", "d", "a", "e"],
                         "cluster1": [0, 0, 1, 0], "cluster2": [0, 2, 0, 3]})
    q, c = request_stream(test, seed=0)
    assert sorted(q) == ["a", "b", "c", "d", "e"]
    assert dict(zip(q, c)) == {"a": 0, "b": 0, "c": 1, "d": 2, "e": 3}
    assert request_stream(test, seed=0)[0] == q
    assert any(request_stream(test, seed=s)[0] != q for s in range(1, 10))


# ---------------------------------------------------------------------- the simulation
QUESTIONS = ["q0", "q1 (same cluster as q0)", "q2 (other cluster, close to q0)", "q3 (far)"]
CLUSTERS = [7, 7, 8, 9]
EMB = unit([1, 0], [0.99, 0.14], [0.98, 0.2], [0, 1])


def test_simulate_counts_hits_and_inserts_misses():
    summary, rec = simulate(QUESTIONS, CLUSTERS, cosine_answer(EMB), 0.95, EMB)
    assert rec["hit"].tolist() == [False, True, True, False]
    assert rec["correct"].tolist() == [False, True, False, False]
    assert rec["candidate"].tolist()[1:] == ["q0", "q0", "q0"]   # hits are not cached
    assert rec["cluster_cached"].tolist() == [False, True, False, False]
    assert summary == pytest.approx({
        "requests": 4, "hits": 2, "wrong_hits": 1, "hit_rate": 0.5, "false_hit_rate": 0.5,
        "saved_call_rate": 0.25, "oracle_rate": 0.25, "cache_size": 2})

    strict, _ = simulate(QUESTIONS, CLUSTERS, cosine_answer(EMB), 0.999, EMB)
    assert strict["hits"] == 0 and strict["cache_size"] == 4
    assert np.isnan(strict["false_hit_rate"])


def test_exact_answer_needs_identical_normalized_text():
    qs = ["How do I learn Python?", "how do i learn python ?", "How do I learn Java?"]
    summary, rec = simulate(qs, [1, 1, 2], exact_answer(qs), 0.5, unit([1, 0], [1, 0], [0, 1]))
    assert rec["hit"].tolist() == [False, True, False]
    assert summary["saved_call_rate"] == pytest.approx(1 / 3)


def test_pair_answer_scores_the_nearest_candidate():
    class Fake:
        calls = []

        def score(self, q1, q2):
            self.calls.append((q1[0], q2[0]))
            return np.array([0.9 if "q1" in q1[0] else 0.1])

    fake = Fake()
    summary, rec = simulate(QUESTIONS, CLUSTERS, pair_answer(fake, QUESTIONS, EMB), 0.5, EMB)
    assert rec["hit"].tolist() == [False, True, False, False]
    assert fake.calls[0] == (QUESTIONS[1], "q0")          # the nearest cached question
    assert fake.calls[1] == (QUESTIONS[2], "q0")


# ------------------------------------------------------------------------ M3 answer()
@pytest.fixture
def m3(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from tests.test_m1 import WORDS, tiny_bi_encoder
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    from semcache.verifiers.neural import RetrieveRerank

    monkeypatch.chdir(tmp_path)
    m1, _ = tiny_bi_encoder(tmp_path)
    ce = tmp_path / "m2"
    ce.mkdir()
    (ce / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
                                            + sorted(set(WORDS))) + "\n")
    BertTokenizerFast(vocab_file=str(ce / "vocab.txt")).save_pretrained(ce)
    BertForSequenceClassification(BertConfig(
        vocab_size=5 + len(set(WORDS)), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
        num_labels=1)).save_pretrained(ce)
    model = RetrieveRerank(k=3, m1=m1, m2=ce)
    model.m2.device = "cpu"
    return model


CACHED = ["how do i learn python ?", "what is the best way to cook rice", "why sky blue ?",
          "learn python fast", "how to cook rice fast"]


def test_m3_answer_reranks_the_m1_top_k(m3):
    emb = m3.m1.encoder.model.encode(CACHED, normalize_embeddings=True)
    cache = CacheIndex.build(CACHED, emb)
    q = "what is the best way to learn python"
    out = m3.answer(q, cache, k=3)
    assert set(out) == {"score", "candidate", "row", "t_encode", "t_search", "t_score"}
    assert min(out["t_encode"], out["t_search"], out["t_score"]) >= 0

    u = m3.m1.encoder.model.encode([q], normalize_embeddings=True)
    top = [CACHED[i] for i in np.argsort(-(emb @ u[0]))[:3]]
    s = m3.m2.score([q] * 3, top)
    assert out["candidate"] == top[int(s.argmax())] == CACHED[out["row"]]
    assert out["score"] == pytest.approx(float(s.max()), abs=1e-6)

    again = m3.answer(q, cache, k=3, emb=u)                 # precomputed embedding (E3)
    assert again["candidate"] == out["candidate"] and again["t_encode"] < 1e-3
    np.testing.assert_allclose(m3.score([q], [top[0]]), m3.m2.score([q], [top[0]]))


def test_rerank_answer_in_the_simulation(m3):
    qs = CACHED + ["how do i learn python fast"]
    emb = m3.m1.encoder.model.encode(qs, normalize_embeddings=True)
    summary, rec = simulate(qs, list(range(len(qs))), rerank_answer(m3, qs, emb, 2), 0.0, emb)
    assert rec["hit"].tolist() == [False] + [True] * 5     # t = 0: every candidate is reused
    assert summary["cache_size"] == 1 and summary["false_hit_rate"] == 1.0


# ---------------------------------------------------------------------- error analysis
def test_classify_misses_finds_retrieval_and_verifier_misses():
    from scripts.e3_errors import classify_misses
    qs, clusters = ["a", "b", "c"], [7, 8, 7]
    emb = unit([1, 0], [0.6, 0.8], [0.5, 0.866])      # c is closer to b than to a
    _, rec = simulate(qs, clusters, cosine_answer(emb), 0.999, emb)   # no hits
    out = classify_misses(rec, emb, k=1)
    assert out[["position", "cached_equivalent", "equivalent_rank"]].values.tolist() == \
        [[2, "a", 2]]
    assert out["cause"].tolist() == ["retrieval"]
    assert classify_misses(rec, emb, k=2)["cause"].tolist() == ["verifier"]
