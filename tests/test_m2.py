"""Tests for M2 (cross-encoder) with a tiny random BERT built on the fly: no downloads."""
import json

import numpy as np
import pandas as pd
import pytest

transformers = pytest.importorskip("transformers")

from scripts.train_m2 import both_orders, main as train_main, sample_pairs
from semcache.verifiers.neural import CrossEncoderVerifier, load_cross_encoder, pair_proba

WORDS = ("how do i learn python fast what is the best way to cook rice why sky blue "
         "can you a an of in on for and is are ?").split()


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """A 1-layer BERT with a single-logit head, saved like a real checkpoint."""
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    path = tmp_path_factory.mktemp("tiny_bert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(WORDS))
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    BertTokenizerFast(vocab_file=str(path / "vocab.txt")).save_pretrained(path)
    config = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32,
                        max_position_embeddings=64, num_labels=1)
    BertForSequenceClassification(config).save_pretrained(path)
    return path


def toy_pairs(n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        q = " ".join(rng.choice(WORDS[:-1], size=rng.integers(3, 8))) + " ?"
        if rng.random() < 0.4:
            rows.append((q, q, 1))
        else:
            rows.append((q, " ".join(rng.choice(WORDS[:-1], size=5)) + " ?", 0))
    return pd.DataFrame(rows, columns=["question1", "question2", "is_duplicate"])


QS1 = ["how do i learn python fast ?", "why is the sky blue ?", "what is rice", "cook"]
QS2 = ["what is the best way to learn python ?", "is sky blue ?", "how to cook rice", "a"]


def test_pair_proba_independent_of_batching(tiny_model):
    tok, model = load_cross_encoder(tiny_model)
    p1 = pair_proba(model, tok, QS1, QS2, batch_size=1, max_length=64)
    p4 = pair_proba(model, tok, QS1, QS2, batch_size=4, max_length=64)
    assert p1.shape == (4,) and np.all((p1 > 0) & (p1 < 1))
    np.testing.assert_allclose(p1, p4, atol=1e-5)   # length sorting and padding are undone


def test_score_is_symmetric_average(tiny_model):
    m2 = CrossEncoderVerifier(checkpoint=tiny_model, max_length=64, device="cpu")
    s = m2.score(QS1, QS2)
    np.testing.assert_allclose(s, m2.score(QS2, QS1), atol=1e-5)
    tok, model = load_cross_encoder(tiny_model)
    forward = pair_proba(model, tok, QS1, QS2, max_length=64)
    backward = pair_proba(model, tok, QS2, QS1, max_length=64)
    np.testing.assert_allclose(s, (forward + backward) / 2, atol=1e-5)


def test_score_edge_cases(tiny_model):
    m2 = CrossEncoderVerifier(checkpoint=tiny_model, device="cpu")
    assert m2.score([], []).shape == (0,)
    with pytest.raises(ValueError):
        m2.score(["a"], [])


def test_load_switches_checkpoint(tiny_model):
    m2 = CrossEncoderVerifier(checkpoint="does/not/exist", device="cpu")
    m2.load(tiny_model)
    assert m2.score(QS1[:1], QS2[:1]).shape == (1,)


def test_sample_pairs_is_stratified():
    df = toy_pairs(1000, 0)
    s = sample_pairs(df, 200, seed=0)
    assert len(s) == 200
    assert abs(s["is_duplicate"].mean() - df["is_duplicate"].mean()) < 0.01
    assert len(sample_pairs(df, 0)) == len(df) == len(sample_pairs(df, 5000))


def test_both_orders():
    df = pd.DataFrame({"question1": ["a", "b"], "question2": ["c", "d"], "is_duplicate": [1, 0]})
    a, b, y = both_orders(df)
    assert a == ["a", "b", "c", "d"] and b == ["c", "d", "a", "b"]
    assert y.tolist() == [1, 0, 1, 0]


def test_train_end_to_end(tiny_model, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    toy_pairs(120, 1).to_csv(data / "train.csv", index=False)
    toy_pairs(40, 2).to_csv(data / "val.csv", index=False)
    out = tmp_path / "m2"
    train_main(["--data-dir", str(data), "--out", str(out), "--base-model", str(tiny_model),
                "--n-pairs", "80", "--epochs", "2", "--patience", "2", "--batch-size", "16",
                "--max-length", "64", "--eval-batch-size", "16", "--lr", "1e-3"])

    log = json.loads((out / "training_log.json").read_text())
    assert len(log["epochs"]) == 2 and log["best_epoch"] in (1, 2)
    assert all(0 <= e["val_pr_auc"] <= 1 for e in log["epochs"])
    s = CrossEncoderVerifier(checkpoint=out, max_length=64, device="cpu").score(QS1, QS2)
    assert s.shape == (4,) and np.all((s >= 0) & (s <= 1))


def test_missing_checkpoint_is_explained(tmp_path):
    m2 = CrossEncoderVerifier(checkpoint=tmp_path / "m2", device="cpu")
    with pytest.raises(FileNotFoundError, match="Google Drive"):
        m2.score(["a"], ["b"])


@pytest.mark.parametrize("select", ["pr_auc", "loss"])
def test_train_saves_epoch_chosen_by_select(tiny_model, tmp_path, select):
    data = tmp_path / "data"
    data.mkdir()
    toy_pairs(120, 1).to_csv(data / "train.csv", index=False)
    toy_pairs(40, 2).to_csv(data / "val.csv", index=False)
    out = tmp_path / "m2"
    train_main(["--data-dir", str(data), "--out", str(out), "--base-model", str(tiny_model),
                "--n-pairs", "80", "--epochs", "3", "--patience", "3", "--select", select,
                "--batch-size", "16", "--max-length", "64", "--eval-batch-size", "16",
                "--lr", "1e-3"])
    log = json.loads((out / "training_log.json").read_text())
    auc = [e["val_pr_auc"] for e in log["epochs"]]
    loss = [e["val_loss"] for e in log["epochs"]]
    expected = int(np.argmax(auc)) if select == "pr_auc" else int(np.argmin(loss))
    assert len(log["epochs"]) == 3                       # patience 3 never stops early
    assert log["best_epoch"] == expected + 1
    assert log["best_val_pr_auc"] == pytest.approx(auc[expected])
