"""Tests for B3 (MLP on pair features), using a fake encoder."""
import numpy as np
import pytest

from semcache.metrics import pr_auc
from semcache.verifiers.baselines import MLPVerifier
from tests.test_b2 import fake_encoder, toy_pairs


def fit_toy(**kwargs) -> MLPVerifier:
    b3 = MLPVerifier(encoder=fake_encoder(), max_epochs=10, **kwargs)
    b3.fit(toy_pairs(400, 0), toy_pairs(100, 1))
    return b3


def noisy(df, rng, rate=0.3):
    """Flip a fraction of labels so that the MLP overfits."""
    df = df.copy()
    flip = rng.random(len(df)) < rate
    df.loc[flip, "is_duplicate"] = 1 - df.loc[flip, "is_duplicate"]
    return df


def test_fit_score_save_load(tmp_path):
    b3 = fit_toy()
    test = toy_pairs(100, 2)
    s = b3.score(test["question1"], test["question2"])
    assert s.shape == (len(test),) and np.all((s >= 0) & (s <= 1))
    y = test["is_duplicate"].to_numpy(bool)
    assert s[y].mean() > s[~y].mean()          # learns the toy rule
    assert b3.score([], []).shape == (0,)

    # s(q, q') == s(q', q)
    np.testing.assert_allclose(s, b3.score(test["question2"], test["question1"]))

    b3.save(tmp_path / "b3.pt")
    loaded = MLPVerifier(encoder=fake_encoder())
    loaded.load(tmp_path / "b3.pt")
    np.testing.assert_allclose(loaded.score(test["question1"], test["question2"]), s)
    assert loaded.best_epoch == b3.best_epoch and loaded.history == b3.history


def test_same_seed_gives_same_scores():
    test = toy_pairs(100, 2)
    a, b = fit_toy(), fit_toy()
    np.testing.assert_array_equal(a.score(test["question1"], test["question2"]),
                                  b.score(test["question1"], test["question2"]))


def test_early_stopping_restores_best_epoch():
    rng = np.random.default_rng(0)
    train, val = noisy(toy_pairs(400, 0), rng), noisy(toy_pairs(200, 1), rng)
    b3 = MLPVerifier(encoder=fake_encoder(), batch_size=32, max_epochs=40, patience=3)
    b3.fit(train, val)

    aucs = [h["val_pr_auc"] for h in b3.history]
    assert len(aucs) < 40                              # stopped before max_epochs
    assert len(aucs) == b3.best_epoch + 3              # ran `patience` epochs past the best
    assert aucs[b3.best_epoch - 1] == max(aucs)

    # The restored weights reproduce the best validation PR-AUC and loss.
    s = b3.score(val["question1"], val["question2"])
    np.testing.assert_allclose(pr_auc(val["is_duplicate"], s), max(aucs), rtol=1e-6)
    p = np.clip(s, 1e-12, 1 - 1e-12)
    y = val["is_duplicate"].to_numpy()
    bce = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    np.testing.assert_allclose(bce, b3.history[b3.best_epoch - 1]["val_loss"], rtol=1e-4)


def test_ablation_changes_input_dim():
    b3 = fit_toy(groups=["cos", "jaccard"])
    assert b3.net[0].in_features == 2
    assert b3.groups == ("cos", "jaccard")


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        MLPVerifier(groups=["cos", "jacard"], cache_path=None)    # misspelled group
    with pytest.raises(ValueError):
        MLPVerifier(groups=[], cache_path=None)
    with pytest.raises(RuntimeError):
        MLPVerifier(encoder=fake_encoder()).score(["a"], ["b"])
    with pytest.raises(RuntimeError):
        MLPVerifier(encoder=fake_encoder()).save("unused.pt")
