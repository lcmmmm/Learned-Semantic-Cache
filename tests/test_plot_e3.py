"""Smoke test for the E3 figure (scripts/plot_e3.py)."""
import pandas as pd

from scripts.plot_e3 import load_summary, main, records_name


def test_plot_e3_reads_runs_and_writes_the_figure(tmp_path):
    rows = [  # B0 has no target; the second M2 row is a rerun and replaces the first
        {"verifier": "b0", "k": None, "target": None, "seed": 0, "requests": 4,
         "wrong_hits": 0, "saved_call_rate": 0.0, "oracle_rate": 0.5},
        {"verifier": "m2", "k": None, "target": 0.9, "seed": 0, "requests": 4,
         "wrong_hits": 1, "saved_call_rate": 0.0, "oracle_rate": 0.5},
        {"verifier": "m2", "k": None, "target": 0.9, "seed": 0, "requests": 4,
         "wrong_hits": 1, "saved_call_rate": 0.25, "oracle_rate": 0.5},
        {"verifier": "m3", "k": 5, "target": 0.95, "seed": 0, "requests": 4,
         "wrong_hits": 0, "saved_call_rate": 0.25, "oracle_rate": 0.5}]
    pd.DataFrame(rows).to_csv(tmp_path / "e3.csv", index=False)
    rec = pd.DataFrame({"correct": [False, True, False, True],
                        "cluster_seen": [False, True, False, True]})
    for v, k in (("b0", None), ("m2", None)):
        rec.to_csv(tmp_path / records_name(v, k, 0.9, 0), index=False)

    summary = load_summary(tmp_path / "e3.csv", 0.9, 0)
    assert set(summary) == {("b0", None), ("m2", None)}
    assert summary[("m2", None)].saved_call_rate == 0.25
    assert records_name("m3", 5, 0.9, 0) == "m3_k5_p0.9_seed0.csv"
    assert records_name("b0", None, 0.9, 0) == "b0_seed0.csv"

    out = tmp_path / "e3.png"
    main(["--summary", str(tmp_path / "e3.csv"), "--records-dir", str(tmp_path),
          "--window", "2", "--out", str(out)])
    assert out.stat().st_size > 0
