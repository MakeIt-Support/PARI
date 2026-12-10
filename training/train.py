#!/usr/bin/env python3
"""PARI training loop — trains the model from randomly initialised weights.

Features: config-driven batches, backpropagation, AdamW with weight decay
groups, warmup + cosine learning-rate schedule, gradient clipping, periodic
validation, checkpointing, resume support, JSONL training logs, overfitting
detection and a wall-clock budget so the run can be split across sessions.

Usage
-----
    python train.py --config configs/pari-tiny-v1.json
    python train.py --config configs/pari-tiny-v1.json --resume checkpoints/pari-tiny-v1/last.pt
    python train.py --config configs/pari-tiny-v1.json --steps 400 --time-budget 240

Every number written to the log is a real measurement from this run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from model import PariConfig, PariLM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class BinaryDataset:
    """Token shard stored as little-endian uint16."""

    def __init__(self, path: str):
        self.path = path
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.size = len(self.data)

    def batch(self, batch_size: int, seq_len: int, generator: torch.Generator):
        if self.size <= seq_len + 1:
            raise ValueError(f"{self.path} too small for seq_len={seq_len}")
        ix = torch.randint(
            self.size - seq_len - 1, (batch_size,), generator=generator
        ).tolist()
        x = np.stack([self.data[i : i + seq_len] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


def lr_at(step: int, cfg: dict) -> float:
    base = cfg["learning_rate"]
    warmup = max(1, cfg["warmup_steps"])
    total = max(1, cfg["max_steps"])
    if step < warmup:
        return base * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    min_lr = base * cfg["min_lr_ratio"]
    return min_lr + 0.5 * (base - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: PariLM, val: BinaryDataset, cfg: dict, seq_len: int, device: str) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    losses = []
    for _ in range(cfg["eval_batches"]):
        x, y = val.batch(cfg["batch_size"], seq_len, gen)
        x, y = x.to(device), y.to(device)
        logits, _, _ = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1)
        )
        losses.append(float(loss))
    model.train()
    return float(np.mean(losses))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "configs/pari-tiny-v1.json"))
    ap.add_argument("--resume", default=None)
    ap.add_argument(
        "--init-from",
        default=None,
        help="load only the weights from a checkpoint and start a new run at step 0 (instruction tuning)",
    )
    ap.add_argument("--steps", type=int, default=None, help="stop after this many steps (this session)")
    ap.add_argument("--time-budget", type=float, default=None, help="stop gracefully after N seconds")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    mcfg = PariConfig.from_dict(cfg["model"])
    tcfg = dict(cfg["training"])
    run_name = args.run_name or f"{cfg['model']['name']}-{cfg['model']['version']}"
    ckpt_dir = os.path.join(ROOT, "training", "checkpoints", run_name)
    log_dir = os.path.join(ROOT, "training", "logs", run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    torch.manual_seed(tcfg["seed"])
    random.seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = "cpu"

    train_path = os.path.join(ROOT, cfg["data"]["train_bin"])
    val_path = os.path.join(ROOT, cfg["data"]["val_bin"])
    train_ds, val_ds = BinaryDataset(train_path), BinaryDataset(val_path)
    meta_path = os.path.join(ROOT, cfg["data"]["meta"])
    provenance = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as fh:
            provenance = json.load(fh)

    model = PariLM(mcfg).to(device)
    n_params = model.num_parameters()

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": tcfg["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=tcfg["learning_rate"],
        betas=(tcfg["beta1"], tcfg["beta2"]),
        eps=1e-8,
    )

    start_step = 0
    tokens_seen = 0
    best_val = float("inf")
    bad_evals = 0
    history = []

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        else:
            print(f"[train] {args.resume} has no optimiser state; starting a fresh one", flush=True)
        start_step = ckpt["step"]
        tokens_seen = ckpt.get("tokens_seen", 0)
        best_val = ckpt.get("best_val", float("inf"))
        bad_evals = ckpt.get("bad_evals", 0)
        history = ckpt.get("history", [])
        print(f"[train] resumed from {args.resume} at step {start_step} (best val {best_val:.4f})", flush=True)
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(
            f"[train] initialised weights from {args.init_from} (step {ckpt.get('step')}); "
            "new optimiser, new schedule",
            flush=True,
        )

    log_path = os.path.join(log_dir, "train.jsonl")
    log_fh = open(log_path, "a", encoding="utf-8")
    print(
        f"[train] run={run_name} params={n_params:,} train_tokens={train_ds.size:,} "
        f"val_tokens={val_ds.size:,} seq_len={mcfg.max_seq_len}",
        flush=True,
    )

    gen = torch.Generator().manual_seed(tcfg["seed"] + start_step)
    session_start = time.time()
    session_steps = 0
    stop_reason = "max_steps"
    final_step = start_step

    for step in range(start_step, tcfg["max_steps"]):
        if args.steps is not None and session_steps >= args.steps:
            stop_reason = "session_steps"
            break
        if args.time_budget is not None and time.time() - session_start > args.time_budget:
            stop_reason = "time_budget"
            break
        if bad_evals >= tcfg["overfit_patience"]:
            stop_reason = "overfitting"
            break

        lr = lr_at(step, tcfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(tcfg["grad_accum_steps"]):
            x, y = train_ds.batch(tcfg["batch_size"], mcfg.max_seq_len, gen)
            x, y = x.to(device), y.to(device)
            logits, _, _ = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)
            )
            (loss / tcfg["grad_accum_steps"]).backward()
            accum_loss += float(loss.detach()) / tcfg["grad_accum_steps"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optimizer.step()

        step_tokens = tcfg["batch_size"] * mcfg.max_seq_len * tcfg["grad_accum_steps"]
        tokens_seen += step_tokens
        session_steps += 1
        final_step = step + 1
        dt = max(time.time() - t0, 1e-6)

        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "step": step + 1,
            "tokens_seen": tokens_seen,
            "lr": round(lr, 8),
            "train_loss": round(accum_loss, 5),
            "train_ppl": round(math.exp(min(accum_loss, 20)), 3),
            "step_seconds": round(dt, 3),
            "tokens_per_second": round(step_tokens / dt, 1),
        }

        if (step + 1) % tcfg["log_interval"] == 0:
            print(
                f"[train] step {step+1}/{tcfg['max_steps']} loss {accum_loss:.4f} "
                f"ppl {math.exp(min(accum_loss,20)):.1f} lr {lr:.2e} "
                f"{record['tokens_per_second']:.0f} tok/s",
                flush=True,
            )

        if (step + 1) % tcfg["eval_interval"] == 0:
            val_loss = evaluate(model, val_ds, tcfg, mcfg.max_seq_len, device)
            record["val_loss"] = round(val_loss, 5)
            record["val_ppl"] = round(math.exp(min(val_loss, 20)), 3)
            improved = val_loss < best_val - 1e-3
            if improved:
                best_val = val_loss
                bad_evals = 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "step": step + 1,
                        "tokens_seen": tokens_seen,
                        "best_val": best_val,
                        "config": mcfg.to_dict(),
                        "history": history,
                        "bad_evals": bad_evals,
                    },
                    os.path.join(ckpt_dir, "best.pt"),
                )
            else:
                bad_evals += 1
            print(
                f"[train] eval step {step+1}: val_loss {val_loss:.4f} "
                f"val_ppl {math.exp(min(val_loss,20)):.1f} "
                f"{'(best)' if improved else f'(no improvement {bad_evals})'}",
                flush=True,
            )
            history.append({"step": step + 1, "train_loss": accum_loss, "val_loss": val_loss})

        log_fh.write(json.dumps(record) + "\n")
        if (step + 1) % 20 == 0:
            log_fh.flush()

        if (step + 1) % tcfg["checkpoint_interval"] == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1,
                    "tokens_seen": tokens_seen,
                    "best_val": best_val,
                    "config": mcfg.to_dict(),
                    "history": history,
                    "bad_evals": bad_evals,
                    "training": tcfg,
                },
                os.path.join(ckpt_dir, "last.pt"),
            )

    # Always leave a resumable checkpoint behind.
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": final_step,
            "tokens_seen": tokens_seen,
            "best_val": best_val,
            "config": mcfg.to_dict(),
            "history": history,
            "bad_evals": bad_evals,
            "training": tcfg,
        },
        os.path.join(ckpt_dir, "last.pt"),
    )
    log_fh.close()

    summary = {
        "run": run_name,
        "stop_reason": stop_reason,
        "step": final_step,
        "max_steps": tcfg["max_steps"],
        "tokens_seen": tokens_seen,
        "parameters": n_params,
        "best_val_loss": None if best_val == float("inf") else round(best_val, 5),
        "best_val_ppl": None if best_val == float("inf") else round(math.exp(min(best_val, 20)), 3),
        "overfit_patience_hits": bad_evals,
        "config": cfg,
        "data": {
            "train_tokens": int(train_ds.size),
            "val_tokens": int(val_ds.size),
            "sources": [
                {k: s.get(k) for k in ("id", "license", "domain", "docs", "approx_tokens", "status")}
                if isinstance(s, dict)
                else {"id": str(s)}
                for s in provenance.get("sources", [])
            ],
        },
        "session_seconds": round(time.time() - session_start, 1),
        "tokens_per_second": round(
            (session_steps * tcfg["batch_size"] * mcfg.max_seq_len * tcfg["grad_accum_steps"])
            / max(time.time() - session_start, 1e-6),
            1,
        ),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "history": history,
    }
    with open(os.path.join(ckpt_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[train] stopped ({stop_reason}) at step {final_step}; {summary['tokens_seen']:,} tokens seen", flush=True)


if __name__ == "__main__":
    main()
