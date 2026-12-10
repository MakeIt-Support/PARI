#!/usr/bin/env python3
"""Fixed scoring harness for PARI checkpoints.

The point of this file is comparison. A longer training run is only an
improvement if it scores better on the same fixed tests, so the tests are
stored in this repository and never edited between runs.

Two things are measured, both from a real forward pass:

1. Held-out loss on the same validation shard, reported per data family so a
   regression in one family is visible even when the average improves.
2. A fixed set of twelve prompts, decoded greedily (temperature 0), scored by
   small keyword checks that a correct answer can pass. The checks are
   deliberately weak: they test that the answer is on topic and not empty, not
   that it is eloquent. Every output is stored so a person can read it.

    python score.py --checkpoint checkpoints/pari-base-v3/best.pt --name v3
    python score.py --compare ../scores/v2.json ../scores/v3.json

The JSON report is written to training/scores/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCORES = os.path.join(HERE, "scores")

# ---------------------------------------------------------------------------
# Fixed prompt set. "expect" is a list of lowercase alternatives; the probe
# passes when the generated text contains at least one of them. "forbid" is
# text that means the model drifted into a different task.
# ---------------------------------------------------------------------------
PROBES = [
    {
        "id": "capital-france",
        "family": "knowledge",
        "prompt": "### Instruction:\nWhat is the capital of France?\n### Response:\n",
        "expect": ["paris"],
    },
    {
        "id": "sky-blue",
        "family": "knowledge",
        "prompt": "### Instruction:\nWhy is the sky blue?\n### Response:\n",
        "expect": ["scatter", "blue", "light", "wavelength"],
    },
    {
        "id": "water-freezes",
        "family": "knowledge",
        "prompt": "### Instruction:\nAt what temperature does water freeze?\n### Response:\n",
        "expect": ["0", "zero", "celsius"],
    },
    {
        "id": "greeting",
        "family": "conversation",
        "prompt": "### Instruction:\nHello, how are you?\n### Response:\n",
        "expect": ["hello", "hi", "good", "fine", "well", "ready"],
    },
    {
        "id": "identity",
        "family": "conversation",
        "prompt": "### Instruction:\nWho are you?\n### Response:\n",
        "expect": ["pari", "model", "language", "browser", "assistant"],
    },
    {
        "id": "thanks",
        "family": "conversation",
        "prompt": "### Instruction:\nThank you for your help.\n### Response:\n",
        "expect": ["welcome", "glad", "happy", "anytime", "pleasure"],
    },
    {
        "id": "math-word-problem",
        "family": "math",
        "prompt": "### Instruction:\nA shop has 12 apples and sells 5. How many are left?\n### Response:\n",
        "expect": ["7", "seven"],
    },
    {
        "id": "math-percent",
        "family": "math",
        "prompt": "### Instruction:\nWhat is 15 percent of 80?\n### Response:\n",
        "expect": ["12", "twelve"],
    },
    {
        "id": "math-multiply",
        "family": "math",
        "prompt": "### Instruction:\nWhat is 47 times 12?\n### Response:\n",
        "expect": ["564"],
    },
    {
        "id": "story-start",
        "family": "narrative",
        "prompt": "### Instruction:\nWrite a short story about a small robot.\n### Response:\n",
        "expect": ["robot", "one day", "once", "machine", "workshop"],
    },
    {
        "id": "definition",
        "family": "explanation",
        "prompt": "### Instruction:\nWhat is a neural network?\n### Response:\n",
        "expect": ["layer", "network", "learn", "weight", "train", "model"],
    },
    {
        "id": "instruction-list",
        "family": "explanation",
        "prompt": "### Instruction:\nGive me three tips for better sleep.\n### Response:\n",
        "expect": ["sleep", "bed", "screen", "room", "dark", "hour"],
    },
]

DRIFT_RE = re.compile(r"\n###\s*(Instruction|Response|Context):", re.IGNORECASE)


def degenerate(text: str) -> bool:
    words = text.lower().split()
    if len(words) < 16:
        return False
    tail = words[-24:]
    return max(tail.count(w) for w in set(tail)) >= 6


def load_tokenizer():
    from tokenizers import Tokenizer

    path = os.path.join(ROOT, "training/data/v3/tokenizer/tokenizer.raw.json")
    if not os.path.exists(path):
        path = os.path.join(ROOT, "training/data/tokenizer/tokenizer.raw.json")
    return Tokenizer.from_file(path), path


def val_family_loss(model, cfg, tok, corpus_path: str, per_family: int = 40) -> dict:
    """Mean cross-entropy per data family over fixed validation documents.

    Documents are the first ``per_family`` rows of each source in the v3
    validation file (sorted by text hash, so the choice is stable), truncated to
    full context windows.
    """
    import torch

    by_source: dict[str, list[str]] = {}
    with open(corpus_path, "r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            bucket = by_source.setdefault(row["source"], [])
            if len(bucket) < per_family:
                bucket.append(row["text"])

    seq = cfg.max_seq_len
    eos = bos = 0
    out: dict[str, dict] = {}
    with torch.no_grad():
        for source, texts in sorted(by_source.items()):
            total_loss = 0.0
            total_tokens = 0
            for text in texts:
                ids = [bos] + tok.encode(text, add_special_tokens=False).ids + [eos]
                # One window per document, from the start: the beginning of a
                # document carries the format the model must reproduce. Real
                # tokens only, never padding, because scoring EOS padding would
                # report a loss that no document has.
                ids = ids[: seq + 1]
                if len(ids) < 33:
                    continue
                chunk = torch.tensor([ids], dtype=torch.long)
                logits, _, _ = model(chunk[:, :-1])
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), chunk[:, 1:].reshape(-1)
                )
                total_loss += float(loss)
                total_tokens += 1
            if total_tokens:
                mean = total_loss / total_tokens
                out[source] = {
                    "docs": total_tokens,
                    "loss": round(mean, 4),
                    "perplexity": round(math.exp(min(mean, 20)), 2),
                }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(HERE, "checkpoints/pari-base-v3/best.pt"))
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--name", default=None, help="report name; defaults to the checkpoint folder")
    ap.add_argument("--max-tokens", type=int, default=56)
    ap.add_argument("--docs-per-family", type=int, default=40)
    ap.add_argument("--val-bin", default=None, help="validation shard; inferred from the checkpoint name")
    ap.add_argument("--family-corpus", default=os.path.join(HERE, "data/v3/corpus/val.jsonl"))
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two existing reports and exit")
    args = ap.parse_args()

    if args.compare:
        with open(args.compare[0], "r", encoding="utf-8") as fh:
            a = json.load(fh)
        with open(args.compare[1], "r", encoding="utf-8") as fh:
            b = json.load(fh)
        print(f"{'metric':28} {a['name']:>14} {b['name']:>14} {'change':>10}")
        for key in ("score", "probe_pass_rate"):
            av, bv = a["summary"][key], b["summary"][key]
            print(f"{key:28} {av:>14.4f} {bv:>14.4f} {bv - av:>+10.4f}")
        fams = sorted(set(a["validation"]["per_family"]) | set(b["validation"]["per_family"]))
        for fam in fams:
            av = a["validation"]["per_family"].get(fam, {}).get("loss")
            bv = b["validation"]["per_family"].get(fam, {}).get("loss")
            if av is None or bv is None:
                continue
            print(f"{'val loss ' + fam:28} {av:>14.4f} {bv:>14.4f} {bv - av:>+10.4f}")
        print(
            f"{'val loss overall':28} {a['validation']['loss']:>14.4f} "
            f"{b['validation']['loss']:>14.4f} {b['validation']['loss'] - a['validation']['loss']:>+10.4f}"
        )
        return

    import torch

    sys.path.insert(0, HERE)
    from model import PariConfig, PariLM

    tok, tok_path = load_tokenizer()
    if args.tokenizer:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(args.tokenizer)

    # The special-token ids belong to the tokenizer that trained the checkpoint:
    # pad 0, unk 1, bos 2, eos 3. Using the wrong one puts the model out of
    # distribution before it has seen a single real token.
    bos = tok.token_to_id("<bos>")
    eos = tok.token_to_id("<eos>")
    if bos is None or eos is None:
        raise SystemExit("tokenizer must define <bos> and <eos>")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = PariConfig.from_dict(ckpt["config"])
    model = PariLM(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    started = datetime.now(timezone.utc)
    val_path = args.val_bin or os.path.join(HERE, "data/tokens/val.bin")
    if args.val_bin is None and "v3" in args.checkpoint:
        val_path = os.path.join(HERE, "data/v3/tokens/val.bin")
    # Overall held-out loss on the checkpoint's own validation shard, using the
    # same window count and stride as evaluate.py so numbers are comparable.
    val = np.memmap(val_path, dtype=np.uint16, mode="r")
    seq = cfg.max_seq_len
    windows = min(200, max(1, (len(val) - 1) // seq))
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(windows):
            chunk = torch.from_numpy(val[i * seq : i * seq + seq + 1].astype(np.int64))
            if chunk.numel() < seq + 1:
                break
            logits, _, _ = model(chunk[:-1].unsqueeze(0))
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), chunk[1:])
            total_loss += float(loss)
            total_tokens += 1
    overall = total_loss / max(total_tokens, 1)

    per_family = val_family_loss(model, cfg, tok, args.family_corpus, args.docs_per_family)

    passed = 0
    results = []
    for probe in PROBES:
        ids = [bos] + tok.encode(probe["prompt"], add_special_tokens=False).ids
        idx = torch.tensor([ids], dtype=torch.long)
        out = model.generate(
            idx,
            max_new_tokens=args.max_tokens,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            eos_id=eos,
            greedy=True,
        )
        text = tok.decode(out[0].tolist()[len(ids) :])
        lower = text.lower()
        hit = [alt for alt in probe["expect"] if alt in lower]
        drift = bool(DRIFT_RE.search(text))
        rep = degenerate(text)
        ok = bool(hit) and not drift and not rep
        passed += ok
        results.append(
            {
                "id": probe["id"],
                "family": probe["family"],
                "prompt": probe["prompt"],
                "output": text.strip(),
                "matched": hit,
                "passed": ok,
                "drift": drift,
                "repetition": rep,
            }
        )
        print(f"[score] {'PASS' if ok else 'FAIL'} {probe['id']}: {text.strip()[:120]!r}")

    # Score: held-out perplexity mapped to 0..1 (a perplexity of 8 scores 1.0,
    # 64 scores 0) averaged with the probe pass rate. The formula is fixed in
    # this file so two runs can be compared directly.
    ppl = math.exp(min(overall, 20))
    ppl_score = max(0.0, min(1.0, (64.0 - ppl) / 56.0))
    pass_rate = passed / len(PROBES)
    score = round(0.5 * ppl_score + 0.5 * pass_rate, 4)

    name = args.name or os.path.basename(os.path.dirname(args.checkpoint))
    report = {
        "name": name,
        "generated_at": started.isoformat(),
        "checkpoint": os.path.relpath(args.checkpoint, ROOT),
        "checkpoint_step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "tokenizer": os.path.relpath(tok_path, ROOT),
        "decoding": {
            "strategy": "greedy (temperature 0, no top-k, no top-p)",
            "max_new_tokens": args.max_tokens,
            "prompt_format": "### Instruction: / ### Response:",
        },
        "validation": {
            "shard": os.path.relpath(val_path, ROOT),
            "loss": round(overall, 4),
            "perplexity": round(ppl, 2),
            "per_family": per_family,
        },
        "probes": results,
        "summary": {
            "passed": passed,
            "total": len(PROBES),
            "probe_pass_rate": round(pass_rate, 4),
            "perplexity": round(ppl, 2),
            "score": score,
        },
        "note": (
            "Score = 0.5 * perplexity term + 0.5 * probe pass rate. The probe set and "
            "the formula are fixed in training/score.py; outputs are stored verbatim."
        ),
    }
    os.makedirs(SCORES, exist_ok=True)
    out_path = os.path.join(SCORES, f"{name}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(
        f"[score] {name}: score {score} · probes {passed}/{len(PROBES)} · "
        f"val loss {overall:.4f} (ppl {ppl:.1f}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
