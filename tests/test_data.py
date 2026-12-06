import pandas as pd
import pytest

from semcache.data import duplicate_clusters, group_split, load_pairs, normalize
from semcache.metrics import threshold_at_precision

ROWS = [
    ("How do I learn Python?", "What is the best way to learn Python?", 1),
    ("What is the best way to learn Python?", "Is Python hard?", 0),
    ("how do I  learn python ?", "Python tutorial for beginners?", 0),  # same text as row 1
    ("What is ML?", "What is machine learning?", 1),
    ("?", "Is this empty?", 0),                                      # dropped
    ("", "Missing question", 0),                                     # dropped
]


@pytest.fixture
def df(tmp_path):
    path = tmp_path / "questions.csv"
    pd.DataFrame(ROWS, columns=["question1", "question2", "is_duplicate"]).to_csv(path, index=False)
    return load_pairs(str(path))


def test_normalize():
    assert normalize("  How do I  learn Python ?? ") == "how do i learn python??"
    assert normalize("Learn C++?") != normalize("Learn C#?")


def test_load_drops_missing_questions(df):
    assert len(df) == 4


@pytest.mark.parametrize("seed", range(20))
def test_connected_pairs_share_a_split(df, seed):
    split = group_split(df, seed=seed)
    assert split[0] == split[1] == split[2]


def test_clusters_use_duplicates_only(df):
    c = duplicate_clusters(df)
    assert c["how do i learn python?"] == c["what is the best way to learn python?"]
    assert c["is python hard?"] != c["how do i learn python?"]


def test_threshold_is_lowest_reaching_target():
    y = [1, 1, 0, 1, 0]
    s = [0.9, 0.8, 0.7, 0.6, 0.1]
    assert threshold_at_precision(y, s, 0.75) == 0.6   # precision 3/4 at t = 0.6
    assert threshold_at_precision(y, s, 1.0) == 0.8
    assert threshold_at_precision([0, 0], [0.9, 0.1], 0.5) is None
