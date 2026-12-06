"""Train the cross-encoder M2 with binary cross-entropy (run on a GPU, e.g. Colab).

  * Sample --n-pairs labelled pairs from train.csv (stratified, so the positive rate
    is kept) and add each pair in both orders.
  * The base encoder gets a single-logit head on BERT's pooled [CLS] vector:
    p = sigmoid(w^T tanh(W_p h_[CLS] + b_p) + b); the pooler (W_p, b_p) is pretrained.
  * After every epoch, validation pairs are scored in both orders and averaged, as at
    inference. The best epoch is chosen by validation PR-AUC (--select, as for B2,
    B3 and M1, since every E1 metric depends only on how scores rank the pairs);
    training stops when it has not improved for --patience epochs, and the best epoch
    is saved to --out. Validation loss is logged as well.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from semcache.metrics import pr_auc
from semcache.verifiers.neural import (default_device, fp16_autocast, load_cross_encoder,
                                       symmetric_proba)


def sample_pairs(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """n pairs drawn without replacement, keeping the share of each label."""
    if n <= 0 or n >= len(df):
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    groups = [g for _, g in df.groupby("is_duplicate")]
    sizes = [round(n * len(g) / len(df)) for g in groups[:-1]]
    sizes.append(n - sum(sizes))                       # sizes add up to exactly n
    parts = [g.sample(n=min(k, len(g)), random_state=seed) for g, k in zip(groups, sizes)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def both_orders(df: pd.DataFrame) -> tuple[list[str], list[str], np.ndarray]:
    """Every pair as (q1, q2) and (q2, q1), with its label repeated."""
    q1, q2 = df["question1"].tolist(), df["question2"].tolist()
    y = df["is_duplicate"].to_numpy(dtype=np.float32)
    return q1 + q2, q2 + q1, np.concatenate([y, y])


def binary_log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-7) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(model, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW; biases and LayerNorm weights are not decayed."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if name.endswith("bias") or "LayerNorm" in name else decay).append(param)
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out", default="checkpoints/m2",
                    help="on Colab, point this to Google Drive so checkpoints survive disconnects")
    ap.add_argument("--base-model", default="sentence-transformers/msmarco-MiniLM-L6-cos-v5")
    ap.add_argument("--n-pairs", type=int, default=100_000)
    ap.add_argument("--epochs", type=int, default=5, help="maximum number of epochs")
    ap.add_argument("--select", choices=("pr_auc", "loss"), default="pr_auc",
                    help="validation metric that picks the saved epoch (default pr_auc; "
                         "--select loss --epochs 3 reproduces the first M2 run)")
    ap.add_argument("--patience", type=int, default=1,
                    help="stop after this many epochs without a better --select metric")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1, help="share of steps for LR warm-up")
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--val-pairs", type=int, default=0,
                    help="validation pairs used per epoch (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 mixed precision")
    ap.add_argument("--log-every", type=int, default=500)
    args = ap.parse_args(argv)

    from transformers import get_linear_schedule_with_warmup

    set_seed(args.seed)
    device = default_device()
    amp = device == "cuda" and not args.no_amp
    print(f"Device: {device} (fp16: {amp})", flush=True)

    read = lambda s: pd.read_csv(f"{args.data_dir}/{s}.csv", keep_default_na=False)
    train_df = sample_pairs(read("train"), args.n_pairs, args.seed)
    val_df = read("val")
    if args.val_pairs:
        val_df = sample_pairs(val_df, args.val_pairs, args.seed)
    a, b, y = both_orders(train_df)
    y_val = val_df["is_duplicate"].to_numpy(dtype=np.float32)
    print(f"Training on {len(train_df):,} pairs x 2 orders = {len(y):,} examples "
          f"(positive rate {y.mean():.3f}); validating on {len(val_df):,} pairs", flush=True)

    tokenizer, model = load_cross_encoder(args.base_model, device)
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    steps_per_epoch = -(-len(y) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps),
                                                total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(args), "epochs": [], "best_epoch": None}
    best, best_loss, bad_epochs = -float("inf"), float("inf"), 0   # best: higher is better

    for epoch in range(1, args.epochs + 1):
        model.train()
        start_time, running = time.time(), 0.0
        perm = rng.permutation(len(y))
        for step, start in enumerate(range(0, len(y), args.batch_size), start=1):
            idx = perm[start:start + args.batch_size]
            enc = tokenizer([a[i] for i in idx], [b[i] for i in idx], padding=True,
                            truncation=True, max_length=args.max_length,
                            return_tensors="pt").to(device)
            target = torch.from_numpy(y[idx]).to(device)
            with fp16_autocast(amp):
                logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits.float(), target)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item()
            if step % args.log_every == 0 or step == steps_per_epoch:
                print(f"  epoch {epoch} step {step:,}/{steps_per_epoch:,}: "
                      f"train loss {running / step:.4f} ({time.time() - start_time:.0f}s)",
                      flush=True)

        p_val = symmetric_proba(model, tokenizer, val_df["question1"], val_df["question2"],
                                batch_size=args.eval_batch_size, max_length=args.max_length,
                                device=device, amp=amp)
        val_loss, val_auc = binary_log_loss(y_val, p_val), pr_auc(y_val, p_val)
        metric = val_auc if args.select == "pr_auc" else -val_loss
        improved = metric > best
        print(f"Epoch {epoch}: train loss {running / steps_per_epoch:.4f}, "
              f"validation loss {val_loss:.4f}, validation PR-AUC {val_auc:.4f}"
              f"{'  (best, saved)' if improved else ''}", flush=True)
        log["epochs"].append({"epoch": epoch, "train_loss": running / steps_per_epoch,
                              "val_loss": val_loss, "val_pr_auc": val_auc,
                              "seconds": time.time() - start_time})
        if improved:
            best, best_loss, bad_epochs, log["best_epoch"] = metric, val_loss, 0, epoch
            log["best_val_pr_auc"] = val_auc
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
        else:
            bad_epochs += 1
        (out / "training_log.json").write_text(json.dumps(log, indent=2))
        if bad_epochs >= args.patience:
            print(f"Validation {args.select} has not improved for {bad_epochs} epoch(s); "
                  "stopping.",
                  flush=True)
            break

    print(f"Best epoch {log['best_epoch']} by validation {args.select} "
          f"(PR-AUC {log['best_val_pr_auc']:.4f}, loss {best_loss:.4f}); "
          f"model saved to {out}", flush=True)


if __name__ == "__main__":
    main()
