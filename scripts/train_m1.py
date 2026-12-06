"""Fine-tune the bi-encoder M1 with InfoNCE, Eq. (3) of the proposal (GPU, e.g. Colab).

A training example is a duplicate pair (q_i, q_i') from train.csv. For anchor q_i, the
candidates are the positives q_j' of the batch and the hard negatives H_i, the labelled
non-duplicates of q_i (at most --max-hard, resampled every epoch). In-batch positives
from q_i's cluster are masked out, so no false negative is pushed away.

After every epoch, the validation PR-AUC of the cosine score (B1's rule) is measured.
The best epoch is saved to --out; training stops after --patience epochs without a gain.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from semcache.metrics import pr_auc
from semcache.verifiers.base import ENCODER


def hard_negative_table(df: pd.DataFrame) -> dict[str, list[str]]:
    """Map each normalized question to the raw texts of its labelled non-duplicates.

    Pairs labelled 0 whose questions share a cluster (label conflicts) are skipped."""
    neg = df[(df["is_duplicate"] == 0) & (df["cluster1"] != df["cluster2"])]
    table = defaultdict(list)
    for n1, n2, q1, q2 in zip(neg["norm1"], neg["norm2"], neg["question1"], neg["question2"]):
        table[n1].append(q2)
        table[n2].append(q1)
    return {k: list(dict.fromkeys(v)) for k, v in table.items()}


def batches(pos: pd.DataFrame, table: dict, batch_size: int, max_hard: int,
            rng: np.random.Generator):
    """One shuffled epoch of (anchors, positives, negatives, owner, cluster).

    negatives[m] is a hard negative of anchors[owner[m]]."""
    q1, q2 = pos["question1"].to_numpy(), pos["question2"].to_numpy()
    n1, n2 = pos["norm1"].to_numpy(), pos["norm2"].to_numpy()
    cluster = pos["cluster1"].to_numpy()
    order = rng.permutation(len(pos))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        swap = rng.random(len(idx)) < 0.5      # either question of a pair can be the anchor
        anchors = np.where(swap, q2[idx], q1[idx]).tolist()
        positives = np.where(swap, q1[idx], q2[idx]).tolist()
        negatives, owner = [], []
        for i, key in enumerate(np.where(swap, n2[idx], n1[idx])):
            cands = table.get(key, [])
            if len(cands) > max_hard:
                cands = [cands[j] for j in rng.choice(len(cands), max_hard, replace=False)]
            negatives += cands
            owner += [i] * len(cands)
        yield anchors, positives, negatives, owner, cluster[idx]


def infonce_loss(a: torch.Tensor, p: torch.Tensor, n: torch.Tensor,
                 cluster: torch.Tensor, owner: torch.Tensor, tau: float) -> torch.Tensor:
    """Eq. (3) for one batch, averaged over anchors.

    a, p: (N, d) unit-norm anchors q_i and positives q_i'; n: (M, d) unit-norm hard
    negatives, n[m] belonging to anchor owner[m]; cluster: (N,) cluster of pair i."""
    i = torch.arange(len(a), device=a.device)
    false_neg = (cluster[:, None] == cluster[None, :]) & (i[:, None] != i[None, :])
    not_own = owner[None, :] != i[:, None]          # H_i holds only q_i's own negatives
    logits = torch.cat([a @ p.T, a @ n.T], dim=1) / tau
    logits = logits.masked_fill(torch.cat([false_neg, not_own], dim=1), float("-inf"))
    return F.cross_entropy(logits, i)              # target of anchor i: its positive, column i


def embed(model, texts: list[str], device: str) -> torch.Tensor:
    """Unit-norm embeddings with gradients (model.encode computes them without)."""
    # Newer sentence-transformers rename tokenize to preprocess and add non-tensor fields.
    prepare = getattr(model, "preprocess", None) or model.tokenize
    features = {k: v.to(device) if torch.is_tensor(v) else v for k, v in prepare(texts).items()}
    return F.normalize(model(features)["sentence_embedding"], dim=-1)


def val_pr_auc(model, val: pd.DataFrame) -> float:
    """PR-AUC of the cosine score on validation pairs, with the current encoder."""
    texts = list(dict.fromkeys(val["question1"].tolist() + val["question2"].tolist()))
    emb = model.encode(texts, batch_size=256, normalize_embeddings=True,
                       convert_to_numpy=True)
    if model.device.type == "mps":
        torch.mps.empty_cache()                # free the memory cached while encoding
    row = {t: k for k, t in enumerate(texts)}
    s = np.sum(emb[val["question1"].map(row)] * emb[val["question2"].map(row)], axis=1)
    return pr_auc(val["is_duplicate"], s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out", default="checkpoints/m1",
                    help="on Colab, point this to Google Drive so checkpoints survive disconnects")
    ap.add_argument("--base-model", default=ENCODER)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.1,
                    help="share of all steps with a linear learning-rate warm-up")
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--max-hard", type=int, default=5,
                    help="hard negatives per anchor; 0 for the ablation without them")
    ap.add_argument("--max-length", type=int, default=128,
                    help="tokens per question; longer ones are truncated (13 of 431,670 "
                         "training questions)")
    ap.add_argument("--limit", type=int, default=None,
                    help="use only the first N pairs of train and val (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer   # heavy imports, load lazily
    from transformers import get_linear_schedule_with_warmup

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    amp = device == "cuda"                     # float16 autocast on the GPU

    train, val = (pd.read_csv(f"{args.data_dir}/{s}.csv", keep_default_na=False)
                  .iloc[:args.limit] for s in ("train", "val"))
    pos = train[train["is_duplicate"] == 1]
    table = hard_negative_table(train)
    has_hard = np.mean([n in table for n in pd.concat([pos["norm1"], pos["norm2"]])])
    print(f"{len(pos):,} duplicate pairs; {has_hard:.1%} of their questions have hard "
          f"negatives; device = {device}", flush=True)

    model = SentenceTransformer(args.base_model, device=device)
    model.max_seq_length = args.max_length     # a batch is padded to its longest question
    steps = math.ceil(len(pos) / args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps * args.epochs),
                                            steps * args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    out = Path(args.out)
    history = [{"epoch": 0, "val_pr_auc": val_pr_auc(model, val)}]
    print(f"epoch 0 (base model): val PR-AUC = {history[0]['val_pr_auc']:.4f}", flush=True)
    best, bad = -math.inf, 0
    for epoch in range(1, args.epochs + 1):
        model.train()                          # model.encode in val_pr_auc sets eval mode
        total, t0 = 0.0, time.time()
        for step, (a, p, n, owner, cluster) in enumerate(
                batches(pos, table, args.batch_size, args.max_hard, rng), 1):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                emb = embed(model, a + p + n, device).float()
            N = len(a)
            loss = infonce_loss(emb[:N], emb[N:2 * N], emb[2 * N:],
                                torch.as_tensor(cluster, device=device),
                                torch.as_tensor(owner, dtype=torch.long, device=device),
                                args.tau)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            if step % 200 == 0 or step == steps:
                print(f"  epoch {epoch} step {step}/{steps}: train loss = {total / step:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)

        auc = val_pr_auc(model, val)
        history.append({"epoch": epoch, "train_loss": total / steps, "val_pr_auc": auc})
        print(f"epoch {epoch}: val PR-AUC = {auc:.4f}", flush=True)
        if auc > best:
            best, bad = auc, 0
            model.save(str(out))
            print(f"  saved to {out}", flush=True)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  no gain for {bad} epoch(s); stopping", flush=True)
                break

    best_epoch = max(history[1:], key=lambda h: h["val_pr_auc"])["epoch"]
    (out / "train_history.json").write_text(json.dumps(
        {"args": vars(args), "best_epoch": best_epoch, "history": history}, indent=2))
    print(f"best epoch {best_epoch}: val PR-AUC = {best:.4f}")


if __name__ == "__main__":
    main()
