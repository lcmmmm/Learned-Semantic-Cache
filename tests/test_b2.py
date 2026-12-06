"""Tests for B2 (logistic regression on pair features), using a fake encoder."""
import zlib

import numpy as np
import pandas as pd
import pytest

from semcache.encoder import CachedEncoder
from semcache.verifiers.baselines import (
    FEATURE_GROUPS,
    LogisticRegressionVerifier,
    feature_columns,
    lexical_features,
    pair_features,
)

D = 8


class FakeModel:
    """Deterministic stand-in for SentenceTransformer: a seeded unit vector per text."""

    def __init__(self):
        self.calls = 0

    def get_sentence_embedding_dimension(self):
        return D

    def encode(self, texts, normalize_embeddings=True, **_):
        self.calls += 1
        rows = []
        for t in texts:
            rng = np.random.default_rng(zlib.crc32(t.lower().encode()))
            v = rng.normal(size=D)
            rows.append(v / np.linalg.norm(v))
        return np.array(rows, dtype=np.float32)


def fake_encoder(tmp_path=None):
    cache = tmp_path / "emb.joblib" if tmp_path else None
    return CachedEncoder("fake", cache_path=cache, model=FakeModel())


def toy_pairs(n=400, seed=0):
    """Duplicates differ only in case, so the fake encoder maps them to the same vector."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        q = f"how do i learn topic {seed}-{i} quickly?"
        if rng.random() < 0.4:
            rows.append((q, q.upper(), 1))
        else:
            rows.append((q, f"what is the history of thing {seed}-{i}?", 0))
    return pd.DataFrame(rows, columns=["question1", "question2", "is_duplicate"])


def test_feature_dimension_is_2d_plus_3():
    x = pair_features(fake_encoder(), ["a b?", "c"], ["a c?", "d e"])
    assert x.shape == (2, 2 * D + 3)


def test_feature_columns_for_ablation():
    assert len(feature_columns(D, ["cos", "jaccard", "lendiff"])) == 3
    assert len(feature_columns(D, ["absdiff"])) == D
    with pytest.raises(ValueError):
        feature_columns(D, ["nope"])


def test_features_are_symmetric():
    enc = fake_encoder()
    a, b = ["how do i code?", "what is C++?"], ["How do I learn to code ?", "what is C#?"]
    np.testing.assert_array_equal(pair_features(enc, a, b), pair_features(enc, b, a))


def test_lexical_features():
    x = lexical_features(["How are you ?"], ["how are they?"])
    # normalize() -> "how are you?" / "how are they?"; tokens {how, are} shared of 4
    assert x[0, 0] == pytest.approx(2 / 4)
    assert x[0, 1] == 0


def test_cosine_feature_matches_embeddings():
    enc = fake_encoder()
    x = pair_features(enc, ["p"], ["q"])
    u, v = enc.encode(["p"]), enc.encode(["q"])
    assert x[0, 0] == pytest.approx(float(u[0] @ v[0]), abs=1e-6)


def test_encoder_caches_and_persists(tmp_path):
    enc = fake_encoder(tmp_path)
    texts = [f"q{i}" for i in range(1500)]
    first = enc.encode(texts)
    calls = enc.model.calls
    enc.encode(texts[::-1])
    assert enc.model.calls == calls            # nothing re-encoded
    enc.save_cache()
    reloaded = CachedEncoder("fake", cache_path=tmp_path / "emb.joblib", model=FakeModel())
    np.testing.assert_array_equal(reloaded.encode(texts), first)
    assert reloaded.model.calls == 0


def test_fit_score_save_load(tmp_path):
    train, val, test = toy_pairs(400, 0), toy_pairs(100, 1), toy_pairs(100, 2)
    b2 = LogisticRegressionVerifier(lambdas=(1e-4, 1e-2), encoder=fake_encoder())
    b2.fit(train, val)
    assert b2.best_lambda in (1e-4, 1e-2)
    assert set(b2.val_results) == {1e-4, 1e-2}

    s = b2.score(test["question1"], test["question2"])
    assert s.shape == (len(test),) and np.all((s >= 0) & (s <= 1))
    y = test["is_duplicate"].to_numpy(bool)
    assert s[y].mean() > s[~y].mean()          # learns the toy rule

    # s(q, q') == s(q', q)
    np.testing.assert_allclose(s, b2.score(test["question2"], test["question1"]))

    b2.save(tmp_path / "b2.joblib")
    loaded = LogisticRegressionVerifier(encoder=fake_encoder())
    loaded.load(tmp_path / "b2.joblib")
    np.testing.assert_allclose(loaded.score(test["question1"], test["question2"]), s)


def test_scaler_uses_training_statistics_only():
    train, val = toy_pairs(300, 0), toy_pairs(100, 1)
    b2 = LogisticRegressionVerifier(lambdas=(1e-3,), encoder=fake_encoder())
    b2.fit(train, val)
    x_train = pair_features(b2.encoder, train["question1"], train["question2"])
    np.testing.assert_allclose(b2.scaler.mean_, x_train.mean(axis=0), rtol=1e-4, atol=1e-6)


def test_ablation_drops_columns():
    b2 = LogisticRegressionVerifier(lambdas=(1e-3,), groups=["cos", "jaccard"],
                                    encoder=fake_encoder())
    b2.fit(toy_pairs(200, 0), toy_pairs(50, 1))
    assert b2.classifier.coef_.shape == (1, 2)
    assert b2.groups == ("cos", "jaccard")


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        LogisticRegressionVerifier(lambdas=(0.0,))
    with pytest.raises(ValueError):
        LogisticRegressionVerifier(groups=["bogus"])
    with pytest.raises(RuntimeError):
        LogisticRegressionVerifier(encoder=fake_encoder()).score(["a"], ["b"])


def test_pair_features_reject_mismatched_lengths():
    with pytest.raises(ValueError):
        pair_features(fake_encoder(), ["hello"], [])