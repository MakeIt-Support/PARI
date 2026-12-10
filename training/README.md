# PARI training pipeline

This directory trains PARI from randomly initialised weights and exports the
result to ONNX for the browser runtime. Netlify only serves the exported files;
training happens wherever this pipeline runs.

## Layout

```
training/
  configs/pari-base-v3.json   model + optimisation configuration of the shipped model
  model.py                    decoder-only Transformer (RoPE, MHA, LayerNorm, tied embeddings)
  prepare_data.py             dataset ingestion, cleaning, provenance, tokenizer training
  rebalance.py                fixed data mixture, built from the downloaded corpus
  curated/                    hand-written conversation text used by the mixture
  train.py                    training loop with resume, checkpointing, overfit detection
  score.py                    fixed scoring harness, used to compare checkpoints
  export_onnx.py              ONNX export + PyTorch parity verification + model card
  evaluate.py                 held-out perplexity and raw generation samples
  data/                       downloaded data, corpus, tokenized shards, tokenizer (gitignored)
  checkpoints/                last.pt / best.pt / summary.json (gitignored)
  logs/                       JSONL training logs (gitignored)
  scores/                     one JSON report per scored checkpoint (committed)
```

## Full run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r training/requirements.txt

# 1. Download, clean, dedupe and record provenance for each source
python training/prepare_data.py corpus --target-tokens 14000000

# 2. Re-mix the corpus to the fixed v3 mixture and write data/v3/corpus
python training/rebalance.py

# 3. Train the byte-level BPE tokenizer on the re-mixed corpus
python training/prepare_data.py tokenizer --vocab-size 4096 --data-root training/data/v3

# 4. Tokenize into uint16 shards
python training/prepare_data.py tokenize --data-root training/data/v3

# 5. Train. A time budget stops the run gracefully and saves a checkpoint.
python training/train.py --config training/configs/pari-base-v3.json --time-budget 9000

# 6. Score the checkpoint on the fixed probe set
python training/score.py --checkpoint training/checkpoints/pari-base-v3/best.pt --name v3

# 7. Export, quantise, verify parity and write the model card
python training/export_onnx.py --checkpoint training/checkpoints/pari-base-v3/best.pt \
  --name pari-base --version v3 --quantize int8

# 8. Held-out perplexity and raw samples for the model card page
python training/evaluate.py --checkpoint training/checkpoints/pari-base-v3/best.pt
```

## Why there is a rebalance stage

The first corpus gave 34% of its budget to short children's stories and 6% to
synthetic arithmetic worksheets. The model then answered most prompts by
continuing a story or starting a drill, which is exactly what the app showed.

`rebalance.py` keeps documents whole and changes only how many are taken from
each source, with character budgets in one place:

| Source | Share in v3 |
| --- | --- |
| Simple English Wikipedia | 26.7% |
| Alpaca instructions | 18.8% |
| TinyStories | 18.3% |
| SQuAD reading comprehension | 13.4% |
| Dolly instructions | 13.3% |
| GSM8K word problems | 8.0% |
| Arithmetic drills | 1.5% |
| Hand-written conversation set | 0.1% |

The split is deterministic (documents are ordered by the hash of their text),
and the validation split uses the same hash rule, so a document cannot appear in
both shards.

## Why there is a scoring stage

Held-out loss alone cannot tell you whether a longer run chats better: a model
can improve its average loss while getting worse at answering a question.
`score.py` therefore measures two things on every checkpoint:

1. held-out loss overall and per data family, on the same shard;
2. twelve fixed prompts, decoded greedily, with a small keyword check each.

The report is written to `training/scores/<name>.json`, and `--compare` prints
the two reports side by side. The probes and the formula are in the file and are
not edited between runs.

## Resuming

`train.py` always writes `checkpoints/<run>/last.pt` and a `summary.json`. To
continue after an interruption (or across several short sessions):

```bash
python training/train.py --config training/configs/pari-base-v3.json \
  --resume training/checkpoints/pari-base-v3/last.pt --time-budget 2700
```

`--steps N` limits a session by steps; `--time-budget S` by wall-clock seconds.
Both stop gracefully, save a checkpoint and append to the JSONL log.

## What the loop does

- batches sampled from a memory-mapped uint16 token shard
- forward pass, cross-entropy loss, backpropagation, gradient clipping
- AdamW with weight decay only on matrices, betas (0.9, 0.95)
- linear warmup then cosine decay to the configured minimum ratio
- validation every `eval_interval` steps on held-out documents
- checkpoint on an interval, and `best.pt` whenever validation improves
- overfitting detection: `overfit_patience` consecutive evaluations without
  improvement stops the run (`stop_reason: "overfitting"`)
- JSONL log with real per-step loss, learning rate, step time and tokens/second
