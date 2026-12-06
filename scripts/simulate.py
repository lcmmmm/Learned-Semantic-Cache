"""E3: cache simulation for one or more verifiers (proposal, Evaluation E3).

The distinct test questions arrive in a random order at a cache that starts empty
(semcache/simulate.py). For each verifier and precision target, the threshold t is the
one E1 chooses on validation pairs; B0 needs none. B1, B2, B3 and M2 retrieve the
nearest cached question with the frozen encoder, M1 with its own; M3 retrieves the top
k with M1 and lets M2 pick (k is ablated with --k). Each run appends a row to --out and
writes one record per request to --records-dir, for the error analysis.

  python -m scripts.simulate b0 b1 b2 b3 m1
  python -m scripts.simulate m2 m3 --k 1 5 10      # needs checkpoints/m1 and checkpoints/m2
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

ALL = ("b0", "b1", "b2", "b3", "m1", "m2", "m3")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("verifiers", nargs="+", choices=ALL, metavar="verifier",
                    help=f"any of {', '.join(ALL)}")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--targets", type=float, nargs="+", default=[0.90, 0.95],
                    help="E1 precision targets that set the thresholds (default 0.90 0.95)")
    ap.add_argument("--k", type=int, nargs="+", default=[5], help="candidates for M3")
    ap.add_argument("--seed", type=int, default=0, help="order of the request stream")
    ap.add_argument("--min-accepted", type=int, default=None,
                    help="as in scripts/evaluate.py (default: its MIN_ACCEPTED)")
    ap.add_argument("--b2", default="checkpoints/b2.joblib")
    ap.add_argument("--b3", default="checkpoints/b3.pt")
    ap.add_argument("--m1", default="checkpoints/m1")
    ap.add_argument("--m2", default="checkpoints/m2")
    ap.add_argument("--out", default="results/e3.csv")
    ap.add_argument("--records-dir", default="results/e3",
                    help="one CSV of per-request records per run ('' to skip)")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    import pandas as pd

    from scripts.evaluate import MIN_ACCEPTED
    from semcache.encoder import CachedEncoder, default_cache_path
    from semcache.metrics import threshold_at_precision
    from semcache.simulate import (cosine_answer, exact_answer, pair_answer, request_stream,
                                   rerank_answer, simulate)
    from semcache.verifiers.base import ENCODER
    from semcache.verifiers.baselines import (CosineThreshold, LogisticRegressionVerifier,
                                              MLPVerifier)
    from semcache.verifiers.neural import (CrossEncoderVerifier, FineTunedBiEncoder,
                                           RetrieveRerank)

    min_accepted = args.min_accepted or MIN_ACCEPTED
    val = pd.read_csv(f"{args.data_dir}/val.csv", keep_default_na=False)
    test = pd.read_csv(f"{args.data_dir}/test.csv", keep_default_na=False)
    questions, clusters = request_stream(test, args.seed)
    print(f"{len(questions):,} distinct test questions in {len(set(clusters)):,} clusters "
          f"(seed {args.seed})", flush=True)

    frozen = CachedEncoder(ENCODER, cache_path=default_cache_path(ENCODER))
    lazy: dict = {}

    def once(key, make):
        if key not in lazy:
            lazy[key] = make()
        return lazy[key]

    def frozen_emb():
        return once("frozen_emb", lambda: frozen.encode(questions))

    def m1():
        return once("m1", lambda: FineTunedBiEncoder(args.m1))

    def m1_emb():
        def make():
            emb = m1().encoder.encode(questions)
            m1().encoder.save_cache()
            return emb
        return once("m1_emb", make)

    def m2():
        return once("m2", lambda: CrossEncoderVerifier(args.m2))

    def verifier(name):
        if name == "b1":
            return once("b1", lambda: CosineThreshold(encoder=frozen))
        if name in ("b2", "b3"):
            def make():
                v = (LogisticRegressionVerifier if name == "b2" else MLPVerifier)(encoder=frozen)
                v.load(args.b2 if name == "b2" else args.b3)
                return v
            return once(name, make)
        return {"m1": m1, "m2": m2, "m3": m2}[name]()   # on labelled pairs M3 scores like M2

    def thresholds(name):
        """E1's validation threshold for each target (None if unreachable)."""
        key = "m2" if name == "m3" else name
        def make():
            print(f"Scoring {len(val):,} validation pairs for {key}...", flush=True)
            s = verifier(key).score(val["question1"].tolist(), val["question2"].tolist())
            return {target: threshold_at_precision(val["is_duplicate"], s, target,
                                                   min_accepted=min_accepted)
                    for target in args.targets}
        return once(("t", key), make)

    def runs(name):
        """(k, target, threshold, answer function) for every run of one verifier."""
        if name == "b0":
            yield None, None, 0.5, exact_answer(questions)      # hit iff identical text
            return
        ts = thresholds(name)
        if name == "m3":
            m3 = RetrieveRerank(m1=args.m1, m2=args.m2)
            m3.m1, m3.m2 = m1(), m2()                           # share the loaded models
            for k in args.k:
                for target, t in ts.items():
                    yield k, target, t, rerank_answer(m3, questions, m1_emb(), k)
            return
        for target, t in ts.items():
            if name in ("b1", "m1"):
                emb = frozen_emb() if name == "b1" else m1_emb()
                yield None, target, t, cosine_answer(emb)
            else:
                yield None, target, t, pair_answer(verifier(name), questions, frozen_emb())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for name in args.verifiers:
        for k, target, t, answer in runs(name):
            label = name + (f" k={k}" if k else "") + (f" P>={target}" if target else "")
            if t is None:
                print(f"{label}: skipped (target unreachable on validation)", flush=True)
                continue
            emb = m1_emb() if name in ("m1", "m3") else frozen_emb()
            print(f"{label}: t = {t:.6f}", flush=True)
            start = time.time()
            summary, rec = simulate(questions, clusters, answer, t, emb, log_every=10_000)
            row = {"verifier": name, "k": k, "target": target, "threshold": t,
                   "seed": args.seed, **summary, "seconds": round(time.time() - start, 1)}
            print(f"  hit rate {summary['hit_rate']:.4f}, false-hit rate "
                  f"{summary['false_hit_rate']:.4f}, saved-call rate "
                  f"{summary['saved_call_rate']:.4f} (oracle {summary['oracle_rate']:.4f})",
                  flush=True)
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            if args.records_dir:
                folder = Path(args.records_dir)
                folder.mkdir(parents=True, exist_ok=True)
                tag = name + (f"_k{k}" if k else "") + (f"_p{target:g}" if target else "")
                rec.to_csv(folder / f"{tag}_seed{args.seed}.csv", index=False)
    frozen.save_cache()
    print(f"Appended results to {out}")


if __name__ == "__main__":
    main()
