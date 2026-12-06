"""Tests for B1 (cosine similarity of frozen-encoder embeddings), using a fake encoder."""
import numpy as np
import pytest

from semcache.encoder import CachedEncoder
from semcache.verifiers.baselines import CosineThreshold


class FakeModel:
    """Maps each text to a fixed unit vector chosen by its first word."""

    VECTORS = {"cat": [1.0, 0.0], "dog": [0.6, 0.8], "car": [0.0, 1.0]}

    def __init__(self):
        self.encoded = []

    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, **_):
        self.encoded.extend(texts)
        return np.array([self.VECTORS[t.split()[0]] for t in texts], dtype=np.float32)


def b1(tmp_path=None):
    model = FakeModel()
    cache = tmp_path / "emb.joblib" if tmp_path else None
    return CosineThreshold(encoder=CachedEncoder("fake", cache_path=cache, model=model)), model


def test_score_is_cosine_and_symmetric():
    verifier, _ = b1()
    s = verifier.score(["cat a", "cat b", "dog"], ["cat c", "car", "car"])
    assert s == pytest.approx([1.0, 0.0, 0.8])
    assert verifier.score(["car"], ["dog"]) == pytest.approx(verifier.score(["dog"], ["car"]))


def test_each_distinct_question_is_encoded_once():
    verifier, model = b1()
    verifier.score(["cat a", "cat a", "dog"], ["dog", "cat a", "cat a"])
    verifier.score(["dog"], ["cat a"])
    assert sorted(model.encoded) == ["cat a", "dog"]


def test_fit_needs_nothing_and_lengths_must_match():
    verifier, _ = b1()
    verifier.fit(None, None)
    assert verifier.has_threshold
    with pytest.raises(ValueError):
        verifier.score(["cat"], ["cat", "dog"])
