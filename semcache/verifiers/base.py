"""The interface shared by all seven verifiers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import pandas as pd

# Leakage-free encoder: fine-tuned on MS MARCO only, unlike all-MiniLM-L6-v2,
# which saw Quora duplicate triplets.
ENCODER = "sentence-transformers/msmarco-MiniLM-L6-cos-v5"


class Verifier(ABC):
    """Every verifier implements one scoring function s(q, q')."""

    name = "base"
    has_threshold = True   # False for B0, which reports a single operating point

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        """Learn parameters on train; use val only for early stopping and hyperparameters."""

    @abstractmethod
    def score(self, q1: Sequence[str], q2: Sequence[str]) -> np.ndarray:
        """Return one score per pair; a higher score means more likely to share an answer."""
