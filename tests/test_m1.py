"""Tests for M1: hard negatives, batching, the loss of Eq. (3), and the verifier."""
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from scripts.train_m1 import batches, hard_negative_table, infonce_loss


def pairs(rows):
    df = pd.DataFrame(rows, columns=["question1", "question2", "is_duplicate",
                                     "cluster1", "cluster2"])
    df["norm1"], df["norm2"] = df["question1"].str.lower(), df["question2"].str.lower()
    return df


def test_hard_negative_table():
    df = pairs([("A", "B", 1, 0, 0),      # duplicate: not a hard negative
                ("A", "C", 0, 0, 1),
                ("A", "C", 0, 0, 1),      # repeated pair: kept once
                ("D", "A", 0, 2, 0),
                ("E", "F", 0, 3, 3)])     # label 0 inside one cluster: skipped
    assert hard_negative_table(df) == {"a": ["C", "D"], "c": ["A"], "d": ["A"]}


def test_batches_keep_pairs_and_owners():
    df = pairs([("A", "B", 1, 0, 0), ("C", "D", 1, 1, 1), ("E", "F", 1, 2, 2)])
    table = {"a": ["X1", "X2", "X3"], "b": ["Y1", "Y2", "Y3"], "c": ["Z"]}
    rng = np.random.default_rng(0)
    seen = []
    for a, p, n, owner, cluster in batches(df, table, 2, 2, rng):
        assert len(a) == len(p) == len(cluster) and len(n) == len(owner)
        for i, (q, q_) in enumerate(zip(a, p)):
            seen.append(frozenset((q, q_)))
            mine = [x for x, o in zip(n, owner) if o == i]
            assert set(mine) <= set(table.get(q.lower(), []))
            assert len(mine) == min(2, len(table.get(q.lower(), [])))
    assert sorted(map(sorted, seen)) == [["A", "B"], ["C", "D"], ["E", "F"]]


def unit(rng, n, d=4):
    return F.normalize(torch.as_tensor(rng.normal(size=(n, d)), dtype=torch.float32), dim=-1)


def test_infonce_loss_matches_eq3():
    rng = np.random.default_rng(0)
    a, p, n = unit(rng, 3), unit(rng, 3), unit(rng, 3)
    cluster = torch.tensor([7, 8, 8])     # pairs 1 and 2 share a cluster
    owner = torch.tensor([0, 0, 2])       # two hard negatives for q_0, one for q_2
    tau = 0.05
    loss = infonce_loss(a, p, n, cluster, owner, tau)

    s, h = (a @ p.T / tau).exp(), (a @ n.T / tau).exp()
    expected = -torch.stack([
        (s[0, 0] / (s[0].sum() + h[0, 0] + h[0, 1])).log(),
        (s[1, 1] / (s[1, 0] + s[1, 1])).log(),           # q_2' is a false negative
        (s[2, 2] / (s[2, 0] + s[2, 2] + h[2, 2])).log(),  # q_1' is a false negative
    ]).mean()
    torch.testing.assert_close(loss, expected)


def test_infonce_loss_without_hard_negatives():
    rng = np.random.default_rng(1)
    a, p = unit(rng, 4), unit(rng, 4)
    loss = infonce_loss(a, p, torch.empty(0, 4), torch.arange(4),
                        torch.empty(0, dtype=torch.long), 0.05)
    torch.testing.assert_close(loss, F.cross_entropy(a @ p.T / 0.05, torch.arange(4)))


# ------------------------------------------------------------- FineTunedBiEncoder
WORDS = "how do i learn python fast what is the best way to cook rice why sky blue ?".split()


def tiny_bi_encoder(path, seed=0):
    """A 1-layer BERT with mean pooling, saved like a train_m1.py checkpoint."""
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizerFast

    bert = path / "bert"
    bert.mkdir(parents=True)
    (bert / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
                                              + sorted(set(WORDS))) + "\n")
    BertTokenizerFast(vocab_file=str(bert / "vocab.txt")).save_pretrained(bert)
    torch.manual_seed(seed)
    BertModel(BertConfig(vocab_size=5 + len(set(WORDS)), hidden_size=16, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=32,
                         max_position_embeddings=64)).save_pretrained(bert)
    st = SentenceTransformer(modules=[models.Transformer(str(bert)), models.Pooling(16)],
                             device="cpu")
    st.save(str(path / "m1"))
    return path / "m1", st


def test_m1_scores_cosine_of_checkpoint(tmp_path, monkeypatch):
    from semcache.verifiers.neural import FineTunedBiEncoder

    monkeypatch.chdir(tmp_path)                 # the embedding cache goes to ./data/...
    ckpt, st = tiny_bi_encoder(tmp_path)
    q1, q2 = ["how do i learn python ?", "why sky blue ?"], ["learn python fast", "cook rice"]
    s = FineTunedBiEncoder(ckpt).score(q1, q2)
    u = st.encode(q1, normalize_embeddings=True)
    v = st.encode(q2, normalize_embeddings=True)
    np.testing.assert_allclose(s, np.sum(u * v, axis=1), atol=1e-5)
    np.testing.assert_allclose(s, FineTunedBiEncoder(ckpt).score(q2, q1), atol=1e-5)


def test_m1_cache_follows_the_weights(tmp_path, monkeypatch):
    import shutil
    from semcache.verifiers.neural import FineTunedBiEncoder

    monkeypatch.chdir(tmp_path)
    ckpt, _ = tiny_bi_encoder(tmp_path / "a", seed=0)
    first = FineTunedBiEncoder(ckpt).encoder.cache_path
    other, _ = tiny_bi_encoder(tmp_path / "b", seed=1)
    shutil.rmtree(ckpt)
    shutil.copytree(other, ckpt)                # "retrained" into the same folder
    assert FineTunedBiEncoder(ckpt).encoder.cache_path != first


def test_m1_missing_checkpoint(tmp_path):
    from semcache.verifiers.neural import FineTunedBiEncoder

    with pytest.raises(FileNotFoundError):
        FineTunedBiEncoder(tmp_path / "m1").score(["a"], ["b"])
