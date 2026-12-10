# PARI training pipeline

This directory trains PARI from randomly initialised weights and exports the
result to ONNX for the browser runtime. Netlify only serves the exported files;
training happens wherever this pipeline runs.

## Layout

```
training/
  configs/pari-tiny-v1.json   model + optimisation configuration
  model.py                    decoder-only Transformer (RoPE, MHA, LayerNorm, tied embeddings)
  prepare_data.py             dataset ingestion, cleaning, provenance, tokenizer training
  train.py                    training loop with resume, checkpointing, overfit detection
  export_onnx.py              ONNX export + PyTorch parity verification + model card
  evaluate.py                 held-out perplexity and raw generation samples
  data/                       downloaded data, corpus, tokenized shards, tokenizer (gitignored)
  checkpoints/                last.pt / best.pt / summary.json (gitignored)
  logs/                       JSONL training logs (gitignored)
```

## Full run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r training/requirements.txt

# 1. Download + clean + dedupe + provenance  (~3.5M tokens of text)
python training/prepare_data.py corpus --target-tokens 3500000

# 2. Train the byte-level BPE tokenizer (4096 tokens)
python training/prepare_data.py tokenizer --vocab-size 4096

# 3. Tokenize into uint16 shards
python training/prepare_data.py tokenize

# 4. Train (CPU: ~2.5k tokens/s on 2 vCPU; ~50 min for the shipped run)
python training/train.py --config training/configs/pari-tiny-v1.json

# 5. Export + verify + write the model card
python training/export_onnx.py

# 6. Measure held-out perplexity and collect raw samples
python training/evaluate.py
```

## Resuming

`train.py` always writes `checkpoints/<run>/last.pt` and a `summary.json`. To
continue after an interruption (or across several short sessions):

```bash
python training/train.py --config training/configs/pari-tiny-v1.json \
  --resume training/checkpoints/pari-tiny-v1/last.pt --time-budget 270
```

`--steps N` limits a session by steps; `--time-budget S` by wall-clock seconds.
Both stop gracefully, save a checkpoint and append to the JSONL log.

## What the loop does

- batches sampled from a memory-mapped uint16 token shard
- forward pass, cross-entropy loss, backpropagation, gradient clipping
- AdamW with weight decay only on matrices, betas (0.9, 0.95)
- linear warmup then cosine decay to 8% of peak learning rate
- validation every `eval_interval` steps on held-out documents
- checkpoint on an interval, and `best.pt` whenever validation improves
- overfitting detection: `overfit_patience` consecutive evaluations without
  improvement stops the run (`stop_reason: "overfitting"`)
- JSONL log with real per-step loss, learning rate, step time and tokens/second

## Measured throughput in this workspace

2 vCPU cloud sandbox, PyTorch CPU, 1.31M parameters, batch 16 × context 192:

- 1,500–7,000 tokens/s depending on contention (median ≈ 2,700)
- ≈ 0.5–1.3 s per optimizer step
- final: train loss 3.446, validation loss 3.876 (perplexity 48.2)

Larger models: increase `d_model`, `n_layers`, `d_ff` and `max_steps`; nothing in
the export or browser runtime assumes the tiny configuration, though the ONNX
file grows roughly 4 bytes per parameter and should be quantised or hosted
externally beyond ~200 MB.
