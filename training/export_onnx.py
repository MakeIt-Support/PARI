#!/usr/bin/env python3
"""Export a trained PARI checkpoint to browser-compatible ONNX.

The exported graph takes the last token plus a KV cache, so the browser can
decode token by token without recomputing the whole prefix:

    input_ids  int64   [1, T]
    past_k     float32 [L, 1, H, P, Dh]
    past_v     float32 [L, 1, H, P, Dh]
    pos_start  int64   []                     absolute position of token 0
    attn_mask  float32 [1, 1, T, P+T]         additive (0 keep / -inf masked)

    logits     float32 [1, T, vocab]
    present_k  float32 [L, 1, H, P+T, Dh]
    present_v  float32 [L, 1, H, P+T, Dh]

The script verifies the ONNX graph against PyTorch (max abs logit error), checks
cached vs uncached decoding, and writes public/weights/model-card.json with the
metrics that were actually measured during training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from model import PariConfig, PariExport, PariLM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Browser package location
PUBLIC_WEIGHTS = os.path.join(ROOT, "public", "weights")


def load_checkpoint(path: str, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = PariConfig.from_dict(ckpt["config"])
    model = PariLM(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt


def causal_mask(seq_len: int, past_len: int) -> torch.Tensor:
    total = past_len + seq_len
    mask = torch.full((seq_len, total), float("-inf"))
    for i in range(seq_len):
        mask[i, : past_len + i + 1] = 0.0
    return mask.view(1, 1, seq_len, total)


def empty_cache(cfg: PariConfig, past: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    shape = (cfg.n_layers, 1, cfg.n_heads, past, cfg.head_dim)
    return torch.zeros(shape), torch.zeros(shape)


@torch.no_grad()
def check_decoding(model: PariLM, cfg: PariConfig, prompt_ids: list[int]) -> None:
    """Cached decoding must match uncached decoding for the whole prompt and
    for one decoded step."""
    idx = torch.tensor([prompt_ids], dtype=torch.long)
    B, T = idx.shape
    logits_full, _, _ = model(idx)

    # Masked dummy cache slot + causal mask, exactly like the browser runtime.
    mask = torch.full((1, 1, T, 1 + T), float("-inf"))
    for q in range(T):
        mask[0, 0, q, 1 : 1 + q + 1] = 0.0
    logits_cache, pk, pv = model(
        idx, *empty_cache(cfg, past=1), torch.zeros((), dtype=torch.int64), mask
    )
    err = float((logits_full - logits_cache).abs().max())
    print(f"[export] cached prefilling max logit error: {err:.2e}")
    if err > 1e-4:
        raise SystemExit("cached and uncached prefill disagree")

    # One incremental step beyond the prompt.
    nxt = torch.tensor([[int(torch.argmax(logits_full[0, -1]))]], dtype=torch.long)
    step_full, _, _ = model(torch.cat((idx, nxt), dim=1))
    cache_len = pk.shape[3]
    step_mask = torch.zeros(1, 1, 1, cache_len + 1)
    step_mask[0, 0, 0, 0] = float("-inf")
    step_cache, _, _ = model(
        nxt,
        pk,
        pv,
        torch.tensor(T, dtype=torch.int64),
        step_mask,
    )
    step_err = float((step_full[:, -1] - step_cache[:, -1]).abs().max())
    print(f"[export] cached incremental-step max logit error: {step_err:.2e}")
    if step_err > 1e-4:
        raise SystemExit("cached and uncached incremental decoding disagree")


@torch.no_grad()
def verify_onnx(
    onnx_path: str,
    model: PariLM,
    cfg: PariConfig,
    prompt_ids: list[int],
    tolerance: float = 2e-4,
    quantized: bool = False,
) -> dict:
    """Feed the exported graph exactly like the browser does (prefill with a
    masked dummy cache slot, then one incremental step) and compare with
    PyTorch."""
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    idx = torch.tensor([prompt_ids], dtype=torch.long)
    T = idx.shape[1]

    # Prefill, straight from the browser's feed layout.
    pk, pv = empty_cache(cfg, past=1)
    mask = torch.full((1, 1, T, 1 + T), float("-inf"))
    for q in range(T):
        mask[0, 0, q, 1 : q + 2] = 0.0
    logits_onnx, present_k, present_v = sess.run(
        None,
        {
            "input_ids": idx.numpy(),
            "past_k": pk.numpy(),
            "past_v": pv.numpy(),
            "pos_start": np.array(0, dtype=np.int64),
            "attn_mask": mask.numpy(),
        },
    )
    logits_pt, _, _ = model(idx, pk, pv, torch.zeros((), dtype=torch.int64), mask)
    err = float(np.abs(logits_pt.numpy() - logits_onnx).max())
    print(f"[export] ONNX prefill vs PyTorch max logit error: {err:.2e}")
    if err > tolerance:
        raise SystemExit(f"ONNX prefill does not match PyTorch (error {err:.3e} > {tolerance:.1e})")

    # One incremental step using the cache the graph itself returned.
    nxt = int(np.argmax(logits_onnx[0, -1]))
    cache_len = present_k.shape[3]
    step_mask = np.zeros((1, 1, 1, cache_len + 1), dtype=np.float32)
    step_mask[0, 0, 0, 0] = -np.inf
    step_onnx = sess.run(
        None,
        {
            "input_ids": np.array([[nxt]], dtype=np.int64),
            "past_k": present_k,
            "past_v": present_v,
            "pos_start": np.array(T, dtype=np.int64),
            "attn_mask": step_mask,
        },
    )[0]
    step_pt = model(torch.cat((idx, torch.tensor([[nxt]])), dim=1))[0][:, -1].numpy()
    step_err = float(np.abs(step_pt - step_onnx[0, -1]).max())
    print(f"[export] ONNX cached step vs PyTorch max logit error: {step_err:.2e}")
    if step_err > tolerance:
        raise SystemExit(f"ONNX cached decoding does not match PyTorch (error {step_err:.3e} > {tolerance:.1e})")

    # A quantised graph cannot match float logits to 1e-4, so also measure how
    # often it still picks the same next token as the reference model.
    agree = int((logits_onnx[0, -1].argmax() == logits_pt[0, -1].numpy().argmax()))
    flat_onnx = logits_onnx.reshape(-1, logits_onnx.shape[-1])
    flat_pt = logits_pt.reshape(-1, logits_pt.shape[-1]).numpy()
    matches = int((flat_onnx.argmax(axis=-1) == flat_pt.argmax(axis=-1)).sum())
    positions = int(flat_onnx.shape[0])
    top1 = (matches + agree) / max(positions + 1, 1)
    print(f"[export] top-1 token agreement vs PyTorch: {top1 * 100:.1f}% over {positions + 1} positions")
    if quantized and top1 < 0.9:
        raise SystemExit(f"quantised graph only agrees with PyTorch on {top1 * 100:.1f}% of top-1 tokens")
    return {
        "max_prefill_error": err,
        "max_step_error": step_err,
        "top1_agreement": round(top1, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "training/checkpoints/pari-tiny-v1/best.pt"))
    ap.add_argument("--out-dir", default=PUBLIC_WEIGHTS)
    ap.add_argument("--name", default="pari-tiny")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--display-name", default=None)
    ap.add_argument("--quantize", choices=["none", "int8"], default="none")
    ap.add_argument("--data-root", default=None, help="v3 data directory; inferred from the checkpoint when omitted")
    args = ap.parse_args()

    if not os.path.exists(args.checkpoint):
        # Fall back to the latest resumable checkpoint.
        alt = os.path.join(os.path.dirname(args.checkpoint), "last.pt")
        if os.path.exists(alt):
            args.checkpoint = alt
        else:
            raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    model, cfg, ckpt = load_checkpoint(args.checkpoint)
    print(f"[export] checkpoint {args.checkpoint} @ step {ckpt['step']}")

    # Sanity check the architecture before exporting.
    with torch.no_grad():
        probe = torch.randint(0, cfg.vocab_size, (2, 9))
        out, _, _ = model(probe)
        assert out.shape == (2, 9, cfg.vocab_size), out.shape
    check_decoding(model, cfg, [1, 5, 9, 12, 200, 300, 41, 7])

    os.makedirs(args.out_dir, exist_ok=True)
    onnx_path = os.path.join(args.out_dir, f"{args.name}-{args.version}.onnx")

    wrapper = PariExport(model).eval()
    L = cfg.n_layers
    idx = torch.tensor([[1, 8, 99]], dtype=torch.long)
    pk, pv = empty_cache(cfg, past=1)
    mask = torch.zeros(1, 1, 3, 4)
    mask[0, 0, 0, 2] = float("-inf")  # token 0 may not see token 1
    mask[0, 0, 0, 3] = float("-inf")
    mask[0, 0, 1, 3] = float("-inf")

    torch.onnx.export(
        wrapper,
        (idx, pk, pv, torch.zeros((), dtype=torch.int64), mask),
        onnx_path,
        input_names=["input_ids", "past_k", "past_v", "pos_start", "attn_mask"],
        output_names=["logits", "present_k", "present_v"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "past_k": {1: "batch", 3: "past"},
            "past_v": {1: "batch", 3: "past"},
            "attn_mask": {0: "batch", 2: "seq", 3: "total"},
            "logits": {0: "batch", 1: "seq"},
            "present_k": {1: "batch", 3: "total"},
            "present_v": {1: "batch", 3: "total"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    size = os.path.getsize(onnx_path)
    print(f"[export] wrote {onnx_path} ({size/1e6:.2f} MB, {L} layers)")

    check = verify_onnx(onnx_path, model, cfg, [1, 5, 9, 12, 200, 300, 41, 7])

    quantization = "float32"
    if args.quantize == "int8":
        # Keep the float graph out of public/ (it is ~4x larger) but use it as
        # the reference the quantised graph is checked against.
        from onnxruntime.quantization import QuantType, quantize_dynamic

        fp32_path = os.path.join(args.out_dir, f"{args.name}-{args.version}.fp32.onnx")
        os.replace(onnx_path, fp32_path)
        quantize_dynamic(fp32_path, onnx_path, weight_type=QuantType.QInt8)
        os.remove(fp32_path)
        size = os.path.getsize(onnx_path)
        print(f"[export] int8 dynamic quantisation -> {size/1e6:.2f} MB")
        check = verify_onnx(
            onnx_path,
            model,
            cfg,
            [1, 5, 9, 12, 200, 300, 41, 7],
            tolerance=0.75,
            quantized=True,
        )
        quantization = "int8 dynamic (MatMul/MatMulInteger)"

    # Copy the tokenizer next to the weights so the app needs one directory.
    data_root = args.data_root or (
        os.path.join(ROOT, "training/data/v3") if "v3" in args.checkpoint else os.path.join(ROOT, "training/data")
    )
    tok_src = os.path.join(data_root, "tokenizer/tokenizer.json")
    tok_dst = os.path.join(args.out_dir, "tokenizer.json")
    with open(tok_src, "r", encoding="utf-8") as fh:
        tok = json.load(fh)
    with open(tok_dst, "w", encoding="utf-8") as fh:
        json.dump(tok, fh, ensure_ascii=False)
    print(f"[export] tokenizer: {tok['vocab_size']} tokens -> {tok_dst}")

    run_dir = os.path.dirname(args.checkpoint)
    summary = {}
    summary_path = os.path.join(run_dir, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as fh:
            summary = json.load(fh)

    logs = []
    log_path = os.path.join(ROOT, "training", "logs", f"{args.name}-{args.version}", "train.jsonl")
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    logs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    train_loss = None
    if logs:
        train_loss = float(np.mean([l["train_loss"] for l in logs[-20:]]))
    val_loss = summary.get("best_val_loss")
    val_ppl = None
    if val_loss is not None:
        val_ppl = float(np.exp(min(val_loss, 20)))

    tcfg = (summary.get("config") or {}).get("training") or ckpt.get("training") or {}

    data_meta = {}
    tokens_meta = os.path.join(data_root, "tokens/meta.json")
    if os.path.exists(tokens_meta):
        with open(tokens_meta, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        data_meta = {
            "train_tokens": meta.get("tokens", {}).get("train", {}).get("tokens"),
            "val_tokens": meta.get("tokens", {}).get("val", {}).get("tokens"),
            "sources": [
                {
                    "id": s.get("id"),
                    "license": s.get("license"),
                    "domain": s.get("domain"),
                    "docs": s.get("docs", 0),
                    "status": s.get("status", "unknown"),
                }
                for s in meta.get("sources", [])
            ],
        }

    card = {
        "name": args.display_name or args.name.replace("-", " ").title(),
        "id": f"{args.name}-{args.version}",
        "version": args.version,
        "architecture": "decoder-only Transformer · RoPE · multi-head causal self-attention · LayerNorm · tied embeddings",
        "weights_file": f"{args.name}-{args.version}.onnx",
        "tokenizer_file": "tokenizer.json",
        "weights_bytes": size,
        "weights_sha256": hashlib.sha256(open(onnx_path, "rb").read()).hexdigest(),
        "quantization": quantization,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "vocab_size": cfg.vocab_size,
        "context_window": cfg.max_seq_len,
        "config": cfg.to_dict(),
        "training": {
            "status": "trained" if val_loss is not None else "in_progress",
            "steps": ckpt["step"],
            "max_steps": summary.get("max_steps"),
            "tokens_seen": int(summary.get("tokens_seen") or ckpt.get("tokens_seen") or 0),
            "train_loss": round(train_loss, 5) if train_loss is not None else None,
            "val_loss": val_loss,
            "val_perplexity": round(val_ppl, 3) if val_ppl else None,
            "optimizer": "AdamW",
            "learning_rate": tcfg.get("learning_rate"),
            "batch_size": tcfg.get("batch_size"),
            "grad_accum_steps": tcfg.get("grad_accum_steps"),
            "warmup_steps": tcfg.get("warmup_steps"),
            "tokens_per_step": (
                int(tcfg.get("batch_size", 0)) * cfg.max_seq_len * int(tcfg.get("grad_accum_steps", 1) or 1)
            ),
            "context": cfg.max_seq_len,
            "hardware": "CPU (2 vCPU cloud sandbox), PyTorch CPU",
            "init": "random (no pretrained weights)",
            "dataset_provenance": os.path.relpath(tokens_meta, ROOT),
            "completed_at": summary.get("completed_at"),
            "history": summary.get("history", []),
            "data": data_meta,
        },
        "knowledge": {
            "note": "Retrieved documents are supplied as context at inference time. They are not baked into the neural weights.",
        },
        "honesty": [
            "All weights here were produced by training the architecture in training/model.py from random initialisation.",
            "Capabilities are limited by model size and the number of tokens actually processed; the metrics above are measured, not estimated.",
            "PARI is not comparable to frontier models such as GPT-4, Gemini or Claude.",
        ],
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "onnx_check": {
            "verified": True,
            **check,
            "tolerance": 0.75 if quantization != "float32" else 2e-4,
            "verified_against": "PyTorch checkpoint",
        },
    }

    card_path = os.path.join(args.out_dir, "model-card.json")
    with open(card_path, "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=2)
    print(f"[export] model card -> {card_path}")
    print(f"[export] parameters: {card['parameters']:,} · vocab: {cfg.vocab_size} · ctx: {cfg.max_seq_len}")


if __name__ == "__main__":
    main()
