#!/usr/bin/env python3
"""Build the instruction-tuning shard for the chat pass.

The base run in v3 mixes stories, encyclopedia text, QA and instructions. A
short second pass on instruction and conversation text only teaches the model the
shape of a reply: "### Instruction:" then "### Response:".

The tokenizer is not retrained here. The same 4096-token vocabulary from the base
run is used, so the two checkpoints are interchangeable in the browser.

    python make_chat_data.py

Output:
    training/data/v3-chat/corpus/{train,val}.jsonl
    training/data/v3-chat/tokens/{train,val}.bin
"""

from __future__ import annotations

import array
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_CORPUS = os.path.join(HERE, "data/v3/corpus")
OUT_ROOT = os.path.join(HERE, "data/v3-chat")
CHAT_SOURCES = {"alpaca", "dolly-15k", "pari-curated"}


def log(message: str) -> None:
    print(f"[chat-data] {message}", flush=True)


def main() -> None:
    out_corpus = os.path.join(OUT_ROOT, "corpus")
    out_tokens = os.path.join(OUT_ROOT, "tokens")
    os.makedirs(out_corpus, exist_ok=True)
    os.makedirs(out_tokens, exist_ok=True)

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(HERE, "data/v3/tokenizer/tokenizer.raw.json"))
    eos = tok.token_to_id("<eos>")
    with open(os.path.join(HERE, "data/v3/tokenizer/tokenizer.json"), "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    assert meta["special_tokens"]["eos"] == eos

    counts = {}
    for split in ("train", "val"):
        src = os.path.join(SRC_CORPUS, f"{split}.jsonl")
        corpus_out = os.path.join(out_corpus, f"{split}.jsonl")
        tokens_out = os.path.join(out_tokens, f"{split}.bin")
        n_docs = n_tokens = 0
        seen: set[str] = set()
        with open(src, "r", encoding="utf-8") as fh, open(corpus_out, "w", encoding="utf-8") as co, open(
            tokens_out, "wb"
        ) as to:
            for line in fh:
                row = json.loads(line)
                if row["source"] not in CHAT_SOURCES:
                    continue
                digest = hashlib.sha1(row["text"].encode("utf-8")).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                co.write(json.dumps(row, ensure_ascii=False) + "\n")
                ids = [i for i in tok.encode(row["text"], add_special_tokens=False).ids if i < 65536] + [eos]
                to.write(array.array("H", ids).tobytes())
                n_docs += 1
                n_tokens += len(ids)
        counts[split] = {"docs": n_docs, "tokens": n_tokens}
        log(f"{split}: {n_docs:,} docs, {n_tokens/1e6:.2f}M tokens")

    provenance = {
        "stage": "chat-data",
        "sources": sorted(CHAT_SOURCES),
        "base_corpus": "training/data/v3/corpus",
        "tokenizer": "training/data/v3/tokenizer/tokenizer.json",
        "counts": counts,
        "note": "Same tokenizer as the base run, so the chat checkpoint loads with the shipped tokenizer.",
    }
    with open(os.path.join(out_corpus, "provenance.json"), "w", encoding="utf-8") as fh:
        json.dump(provenance, fh, indent=2)
    with open(os.path.join(out_tokens, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({**provenance, "tokens": {k: {"tokens": v["tokens"]} for k, v in counts.items()}}, fh, indent=2)
    log("chat shards ready")


if __name__ == "__main__":
    main()
