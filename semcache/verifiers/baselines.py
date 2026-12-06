"""Baselines B0-B3."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from semcache.data import normalize
from semcache.encoder import CachedEncoder, default_cache_path
from semcache.metrics import pr_auc
from semcache.verifiers.base import ENCODER, Verifier

import torch
from torch import nn


class ExactMatch(Verifier):
    """B0: a conventional cache that reuses an answer only for identical normalized text."""

    name = "b0"
    has_threshold = False

    def score(self, q1: Sequence[str], q2: Sequence[str]) -> np.ndarray:
        return np.array([normalize(a) == normalize(b) for a, b in zip(q1, q2)], dtype=float)


class CosineThreshold(Verifier):
    """B1: static-threshold semantic cache, s = cos(f(q), f(q')) with a frozen encoder."""

    name = "b1"

    def __init__(
        self,
        model_name: str = ENCODER,
        cache_path: str | Path | None = "default",
        encoder: CachedEncoder | None = None,
    ) -> None:
        self.model_name = model_name
        if cache_path == "default":
            cache_path = default_cache_path(model_name)
        self.cache_path = cache_path
        self._encoder = encoder

    @property
    def encoder(self) -> CachedEncoder:
        if self._encoder is None:
            self._encoder = CachedEncoder(self.model_name, cache_path=self.cache_path)
        return self._encoder

    def score(self, q1: Sequence[str], q2: Sequence[str]) -> np.ndarray:
        q1, q2 = list(q1), list(q2)
        if len(q1) != len(q2):
            raise ValueError("q1 and q2 must have the same length.")
        self.encoder.encode(q1 + q2)        # encode every distinct question once (cached)
        u, v = self.encoder.encode(q1), self.encoder.encode(q2)
        return np.sum(u * v, axis=1)        # unit-norm, so dot = cosine


# ---------------------------------------------------------------------------
# Pair features, Eq. (1):  x = [cos(u,v), |u-v|, u*v, J(q,q'), |l_q - l_q'|]
# ---------------------------------------------------------------------------
FEATURE_GROUPS = ("cos", "absdiff", "prod", "jaccard", "lendiff")


def feature_slices(d: int) -> dict[str, slice]:
    """Column range of each feature group in the full (2d+3)-dimensional x."""
    return {
        "cos": slice(0, 1),
        "absdiff": slice(1, d + 1),
        "prod": slice(d + 1, 2 * d + 1),
        "jaccard": slice(2 * d + 1, 2 * d + 2),
        "lendiff": slice(2 * d + 2, 2 * d + 3),
    }


def feature_columns(d: int, groups: Sequence[str] = FEATURE_GROUPS) -> np.ndarray:
    """Column indices kept when only `groups` are used (for the B2 ablation)."""
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}")
    if not groups:
        raise ValueError("at least one feature group is required")
    sl = feature_slices(d)
    return np.concatenate([np.arange(sl[g].start, sl[g].stop) for g in FEATURE_GROUPS
                           if g in groups])


def lexical_features(q1: Sequence[str], q2: Sequence[str]) -> np.ndarray:
    """Jaccard overlap of token sets and absolute token-length difference, shape (n, 2)."""
    out = np.empty((len(q1), 2), dtype=np.float32)
    for i, (a, b) in enumerate(zip(q1, q2)):
        ta, tb = normalize(a).split(), normalize(b).split()
        sa, sb = set(ta), set(tb)
        union = sa | sb
        out[i, 0] = len(sa & sb) / len(union) if union else 0.0
        out[i, 1] = abs(len(ta) - len(tb))
    return out


def pair_features(
    encoder: CachedEncoder,
    q1: Sequence[str],
    q2: Sequence[str],
    groups: Sequence[str] = FEATURE_GROUPS,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """Symmetric pair features from a frozen encoder; every group is symmetric in q, q'.

    The encoder receives raw text; Jaccard and length use normalize() tokens.
    """
    q1, q2 = list(q1), list(q2)
    if len(q1) != len(q2):
        raise ValueError("q1 and q2 must have the same length.")

    encoder.encode(q1 + q2)        # encode every distinct question once (cached)
    d = encoder.dim
    cols = feature_columns(d, groups)
    full = np.empty((min(chunk_size, len(q1)), 2 * d + 3), dtype=np.float32)
    out = np.empty((len(q1), len(cols)), dtype=np.float32)

    for start in range(0, len(q1), chunk_size):   # chunks bound temporary memory
        end = min(start + chunk_size, len(q1))
        u = encoder.encode(q1[start:end])
        v = encoder.encode(q2[start:end])
        x = full[: end - start]
        x[:, 0] = np.sum(u * v, axis=1)            # unit-norm, so dot = cosine
        x[:, 1:d + 1] = np.abs(u - v)
        x[:, d + 1:2 * d + 1] = u * v
        x[:, 2 * d + 1:] = lexical_features(q1[start:end], q2[start:end])
        out[start:end] = x[:, cols]
    return out


class LogisticRegressionVerifier(Verifier):
    """B2: L2-regularized logistic regression on symmetric pair features, Eqs. (1)-(2).

    Eq. (2) minimizes (1/N) sum CE + lambda ||w||^2; sklearn minimizes
    C sum CE + (1/2) ||w||^2, so C = 1 / (2 lambda N). The bias b is not penalized.
    lambda is chosen by validation PR-AUC.
    """

    name = "b2"

    def __init__(
        self,
        model_name: str = ENCODER,
        lambdas: Sequence[float] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
        groups: Sequence[str] = FEATURE_GROUPS,
        cache_path: str | Path | None = "default",
        encoder: CachedEncoder | None = None,
        max_iter: int = 2000,
    ) -> None:
        if not lambdas or any(lam <= 0 for lam in lambdas):
            raise ValueError("lambdas must be positive.")
        self.model_name = model_name
        self.lambdas = tuple(lambdas)
        self.groups = tuple(g for g in FEATURE_GROUPS if g in groups)
        feature_columns(1, self.groups)            # validate group names early
        if cache_path == "default":
            cache_path = default_cache_path(model_name)
        self.cache_path = cache_path
        self.max_iter = max_iter
        self._encoder = encoder

        self.scaler: StandardScaler | None = None
        self.classifier: LogisticRegression | None = None
        self.best_lambda: float | None = None
        self.val_results: dict[float, float] = {}

    @property
    def encoder(self) -> CachedEncoder:
        if self._encoder is None:
            self._encoder = CachedEncoder(self.model_name, cache_path=self.cache_path)
        return self._encoder

    def features(self, q1, q2) -> np.ndarray:
        return pair_features(self.encoder, q1, q2, self.groups)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        print(f"B2 feature groups: {', '.join(self.groups)}", flush=True)
        print("Building training features...", flush=True)
        x_train = self.features(train["question1"], train["question2"])
        print("Building validation features...", flush=True)
        x_val = self.features(val["question1"], val["question2"])
        self.encoder.save_cache()
        y_train = train["is_duplicate"].to_numpy(dtype=int)
        y_val = val["is_duplicate"].to_numpy(dtype=int)

        # Standardize with training-set statistics only.
        self.scaler = StandardScaler(copy=False)
        x_train = self.scaler.fit_transform(x_train)
        x_val = self.scaler.transform(x_val)

        n = len(y_train)
        best_auc = -np.inf
        self.val_results = {}
        for lam in self.lambdas:
            c = 1.0 / (2.0 * lam * n)
            clf = LogisticRegression(C=c, solver="lbfgs", max_iter=self.max_iter)
            clf.fit(x_train, y_train)
            auc = pr_auc(y_val, self._positive_proba(clf, x_val))
            self.val_results[lam] = auc
            print(f"  lambda={lam:g} (C={c:.3g}): validation PR-AUC = {auc:.4f}", flush=True)
            if auc > best_auc:
                best_auc, self.best_lambda, self.classifier = auc, lam, clf
        print(f"Selected lambda={self.best_lambda:g}; validation PR-AUC = {best_auc:.4f}",
              flush=True)

    @staticmethod
    def _positive_proba(clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
        pos = int(np.flatnonzero(clf.classes_ == 1)[0])
        return clf.predict_proba(x)[:, pos]

    def score(self, q1, q2) -> np.ndarray:
        if self.classifier is None:
            raise RuntimeError("Call fit(train, val) or load(path) before score().")
        q1, q2 = list(q1), list(q2)
        if not q1:
            return np.empty(0, dtype=float)
        x = self.scaler.transform(self.features(q1, q2))
        return self._positive_proba(self.classifier, x)

    def save(self, path) -> None:
        """Save fitted parameters (not the encoder or its embeddings)."""
        if self.classifier is None:
            raise RuntimeError("Fit the model before saving.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model_name": self.model_name,
            "groups": self.groups,
            "lambdas": self.lambdas,
            "best_lambda": self.best_lambda,
            "val_results": self.val_results,
            "scaler": self.scaler,
            "classifier": self.classifier,
        }, path)
        print(f"Saved B2 model to {path}", flush=True)

    def load(self, path) -> None:
        state = joblib.load(path)
        if state["model_name"] != self.model_name:
            self.model_name = state["model_name"]
            self.cache_path = default_cache_path(self.model_name)
            self._encoder = None
        self.groups = state["groups"]
        self.lambdas = state["lambdas"]
        self.best_lambda = state["best_lambda"]
        self.val_results = state["val_results"]
        self.scaler = state["scaler"]
        self.classifier = state["classifier"]
        print(f"Loaded B2 model from {path} (groups: {', '.join(self.groups)}, "
              f"lambda={self.best_lambda:g})", flush=True)


class MLPVerifier(Verifier):
    """B3: MLP with two ReLU hidden layers and dropout on the same x as B2."""

    name = "b3"
    
    def __init__(
        self,
        model_name: str = ENCODER,
        groups: Sequence[str] = FEATURE_GROUPS,
        cache_path: str | Path | None = "default",
        encoder: CachedEncoder | None = None,
        hidden: tuple[int, int] = (256, 64),
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 512,
        max_epochs: int = 30,
        patience: int = 3,
        seed: int = 42,
    ) -> None:
        self.model_name = model_name
        feature_columns(1, groups)            # validate group names early
        self.groups = tuple(g for g in FEATURE_GROUPS if g in groups)
        if cache_path == "default":
            cache_path = default_cache_path(model_name)
        self.cache_path = cache_path
        self._encoder = encoder
        
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        
        self.scaler: StandardScaler | None = None
        self.net: nn.Sequential | None = None
        self.best_epoch: int | None = None
        self.history: list[dict] = []
    
    @property
    def encoder(self) -> CachedEncoder:
        if self._encoder is None:
            self._encoder = CachedEncoder(self.model_name, cache_path=self.cache_path)
        return self._encoder
    
    def features(self, q1, q2) -> np.ndarray:
        return pair_features(self.encoder, q1, q2, self.groups)
    
    def _build_net(self, in_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, self.hidden[0]),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden[0], self.hidden[1]),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden[1], 1)
        )

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        print(f"B3 feature groups: {', '.join(self.groups)}", flush=True)
        print("Building training features...", flush=True)
        x_train = self.features(train["question1"], train["question2"])
        print("Building validation features...", flush=True)
        x_val = self.features(val["question1"], val["question2"])
        self.encoder.save_cache()

        # Standardize with training-set statistics only.
        self.scaler = StandardScaler(copy=False)
        x_train = torch.as_tensor(self.scaler.fit_transform(x_train), dtype=torch.float32)
        x_val = torch.as_tensor(self.scaler.transform(x_val), dtype=torch.float32)
        y_train = torch.as_tensor(train["is_duplicate"].to_numpy(), dtype=torch.float32)
        y_val = torch.as_tensor(val["is_duplicate"].to_numpy(), dtype=torch.float32)

        torch.manual_seed(self.seed)
        self.net = self._build_net(x_train.shape[1])
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr,
                                     weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()

        # The best epoch is chosen by validation PR-AUC, as for B2 and M1.
        best_auc, best_state, bad_epochs = -np.inf, None, 0
        self.history = []
        for epoch in range(1, self.max_epochs + 1):
            self.net.train()
            order = torch.randperm(len(x_train))
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                loss = loss_fn(self.net(x_train[idx]).squeeze(1), y_train[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(idx)
            train_loss = total / len(x_train)

            self.net.eval()
            with torch.no_grad():
                logits = self.net(x_val).squeeze(1)
            val_loss = loss_fn(logits, y_val).item()
            val_auc = pr_auc(y_val.numpy(), logits.numpy())   # sigmoid keeps the ranking
            self.history.append({"epoch": epoch, "train_loss": train_loss,
                                 "val_loss": val_loss, "val_pr_auc": val_auc})
            print(f"  epoch {epoch}: train loss = {train_loss:.4f}, validation loss = "
                  f"{val_loss:.4f}, validation PR-AUC = {val_auc:.4f}", flush=True)

            if val_auc > best_auc:
                best_auc, self.best_epoch, bad_epochs = val_auc, epoch, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        self.net.load_state_dict(best_state)       # restore the best epoch's weights
        self.net.eval()
        print(f"Selected epoch {self.best_epoch}; validation PR-AUC = {best_auc:.4f}",
              flush=True)

    def score(self, q1, q2) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Call fit(train, val) or load(path) before score().")
        q1, q2 = list(q1), list(q2)
        if not q1:
            return np.empty(0, dtype=float)
        x = torch.as_tensor(self.scaler.transform(self.features(q1, q2)), dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            logits = self.net(x).squeeze(1).double()   # float64: confident pairs don't all round to 1.0
        return torch.sigmoid(logits).numpy()

    def save(self, path) -> None:
        """Save fitted parameters (not the encoder or its embeddings)."""
        if self.net is None:
            raise RuntimeError("Fit the model before saving.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_name": self.model_name,
            "groups": self.groups,
            "in_dim": self.net[0].in_features,
            "hidden": self.hidden,
            "dropout": self.dropout,
            "best_epoch": self.best_epoch,
            "history": self.history,
            "scaler": self.scaler,
            "state_dict": self.net.state_dict(),
        }, path)
        print(f"Saved B3 model to {path}", flush=True)

    def load(self, path) -> None:
        state = torch.load(path, weights_only=False)   # holds a pickled sklearn scaler
        if state["model_name"] != self.model_name:
            self.model_name = state["model_name"]
            self.cache_path = default_cache_path(self.model_name)
            self._encoder = None
        self.groups = state["groups"]
        self.hidden = state["hidden"]
        self.dropout = state["dropout"]
        self.best_epoch = state["best_epoch"]
        self.history = state["history"]
        self.scaler = state["scaler"]
        self.net = self._build_net(state["in_dim"])
        self.net.load_state_dict(state["state_dict"])
        self.net.eval()
        print(f"Loaded B3 model from {path} (groups: {', '.join(self.groups)}, "
              f"epoch {self.best_epoch})", flush=True)
