#!/usr/bin/env python3
"""PARI dataset ingestion and processing pipeline.

Downloads a small, explicitly chosen set of Hugging Face datasets (never "all of
them"), verifies their licences, cleans and deduplicates samples, records
provenance, trains the PARI byte-level BPE tokenizer on the cleaned corpus and
writes tokenized binary shards for training.

Stages
------
    python prepare_data.py corpus     # download + filter + dedupe -> jsonl
    python prepare_data.py tokenizer  # train tokenizer on corpus.jsonl
    python prepare_data.py tokenize   # tokenizer -> train.bin / val.bin

Nothing is claimed to be "trained on" here. Training happens in train.py and
the model card is only written when training actually ran.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, Iterator, List, Optional

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CORPUS_DIR = os.path.join(DATA_DIR, "corpus")
TOKEN_DIR = os.path.join(DATA_DIR, "tokens")
HF_CACHE = os.path.join(DATA_DIR, "hf")

# ---------------------------------------------------------------------------
# Source catalogue. Every source is used deliberately: licence checked by hand,
# domain labelled, row budget capped. Weights control the sampled token budget.
# ---------------------------------------------------------------------------
SOURCES: List[dict] = [
    {
        "id": "tinystories",
        "hf_id": "roneneldan/TinyStories",
        "file": "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
        "split_file": "data/validation-00000-of-00001-869c898b519ad725.parquet",
        "license": "CDLA-Sharing-1.0",
        "license_url": "https://cdla.dev/sharing-1-0/",
        "domain": "english / narrative / early reading",
        "weight": 0.34,
        "max_docs": 70000,
        "format": "story",
    },
    {
        "id": "wikipedia-simple",
        "hf_id": "wikimedia/wikipedia",
        "file": "20231101.simple/train-00000-of-00001.parquet",
        "license": "CC BY-SA 3.0 / GFDL",
        "license_url": "https://www.wikipedia.org/wiki/Wikipedia:Copyrights",
        "domain": "general knowledge / encyclopaedic",
        "weight": 0.20,
        "max_docs": 40000,
        "format": "article",
    },
    {
        "id": "alpaca",
        "hf_id": "tatsu-lab/alpaca",
        "file": "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/datasets/tatsu-lab/alpaca",
        "domain": "instruction following / general tasks",
        "weight": 0.14,
        "max_docs": 40000,
        "format": "alpaca",
    },
    {
        "id": "dolly-15k",
        "hf_id": "databricks/databricks-dolly-15k",
        "file": "databricks-dolly-15k.jsonl",
        "license": "CC BY-SA 3.0",
        "license_url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
        "domain": "conversational instructions",
        "weight": 0.10,
        "max_docs": 15000,
        "format": "instruction",
    },
    {
        "id": "squad",
        "hf_id": "rajpurkar/squad",
        "file": "plain_text/train-00000-of-00001.parquet",
        "license": "CC BY-SA 4.0",
        "license_url": "https://huggingface.co/datasets/rajpurkar/squad",
        "domain": "reading comprehension / QA",
        "weight": 0.10,
        "max_docs": 30000,
        "format": "qa",
    },
    {
        "id": "gsm8k",
        "hf_id": "openai/gsm8k",
        "file": "main/train-00000-of-00001.parquet",
        "license": "MIT",
        "license_url": "https://huggingface.co/datasets/openai/gsm8k",
        "domain": "mathematics / word problems",
        "weight": 0.06,
        "max_docs": 7500,
        "format": "math",
    },
    {
        "id": "arithmetic-drills",
        "synthetic": "arithmetic",
        "license": "generated locally (CC0)",
        "license_url": "",
        "domain": "arithmetic drills / worked decimal arithmetic",
        "weight": 0.06,
        "max_docs": 60000,
        "format": "drill",
    },
]

EXPLICIT_TERMS = {
    "porn", "pornographic", "nigger", "faggot", "rape", "molest", "bestiality",
    "incest", "cocaine", "methamphetamine", "suicide method", "beheading",
}
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WS_RE = re.compile(r"[ \t\u00a0]+")
MULTI_NL_RE = re.compile(r"\n{3,}")
HEX_HASH_RE = re.compile(r"\b[0-9a-f]{16,}\b")


def log(msg: str) -> None:
    print(f"[prepare] {msg}", flush=True)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = CONTROL_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = WS_RE.sub(" ", text)
    text = MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def quality_ok(text: str, min_alpha_ratio: float = 0.55) -> tuple[bool, str]:
    if len(text) < 120:
        return False, "too_short"
    if len(text) > 20000:
        return False, "too_long"
    letters = sum(ch.isalpha() for ch in text)
    if letters / max(len(text), 1) < min_alpha_ratio:
        return False, "low_alpha_ratio"
    if HEX_HASH_RE.search(text):
        return False, "machine_dump"
    low = text.lower()
    if any(term in low for term in EXPLICIT_TERMS):
        return False, "explicit"
    # Degenerate repetition, e.g. "haha haha haha ..." a hundred times.
    words = low.split()
    if len(words) > 40:
        tail = words[-40:]
        if len(set(tail)) < 6:
            return False, "degenerate_repetition"
    return True, "ok"


def fmt_doc(source: dict, row: dict) -> Optional[str]:
    kind = source["format"]
    try:
        if kind == "story":
            return str(row["text"])
        if kind == "article":
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", ""))
            return f"{title}\n\n{body}" if title else body
        if kind == "instruction":
            inst = str(row.get("instruction", "")).strip()
            ctx = str(row.get("context", "")).strip()
            resp = str(row.get("response", "")).strip()
            if not resp:
                return None
            prompt = f"### Instruction:\n{inst}"
            if ctx:
                prompt += f"\n### Context:\n{ctx}"
            return f"{prompt}\n### Response:\n{resp}"
        if kind == "math":
            q = str(row.get("question", "")).strip()
            a = str(row.get("answer", "")).strip()
            return f"Question: {q}\nAnswer: {a}" if q and a else None
        if kind == "drill":
            items = row.get("items") or []
            blocks = [f"Question: {q}\nAnswer: {q} = {v}. The answer is {v}." for q, v in items]
            return "Arithmetic drills.\n\n" + "\n\n".join(blocks) if blocks else None
        if kind == "alpaca":
            inst = str(row.get("instruction", "")).strip()
            extra = str(row.get("input", "")).strip()
            out = str(row.get("output", "")).strip()
            if not inst or not out:
                return None
            prompt = f"### Instruction:\n{inst}"
            if extra:
                prompt += f"\n### Context:\n{extra}"
            return f"{prompt}\n### Response:\n{out}"
        if kind == "qa":
            ctx = str(row.get("context", "")).strip()
            q = str(row.get("question", "")).strip()
            answers = row.get("answers") or {}
            texts = answers.get("text") if isinstance(answers, dict) else None
            a = texts[0] if texts else ""
            if not ctx or not q or not a:
                return None
            return f"{ctx}\n\nQuestion: {q}\nAnswer: {a}"
    except Exception:  # noqa: BLE001 - malformed rows are skipped, not fatal
        return None
    return None


def download(source: dict, which: str = "file") -> str:
    from huggingface_hub import hf_hub_download

    rel = source["file"] if which == "file" else source.get("split_file")
    if not rel:
        raise KeyError(which)
    os.makedirs(HF_CACHE, exist_ok=True)
    return hf_hub_download(
        repo_id=source["hf_id"],
        filename=rel,
        repo_type="dataset",
        cache_dir=HF_CACHE,
    )


def arithmetic_rows(count: int, seed: int) -> Iterator[dict]:
    """Rule-generated arithmetic drills (no model involved).

    Every answer is computed by Python's arithmetic, then written out with the
    working shown, so the corpus contains verifiable multi-digit arithmetic
    rather than invented numbers. One document is a small worksheet of 4-6
    problems, which keeps each sample long enough to pass the length filter.
    Deterministic for a fixed seed.
    """
    rng = random.Random(seed)
    made = 0
    while made < count:
        items = []
        for _ in range(rng.randint(4, 6)):
            kind = rng.random()
            if kind < 0.40:
                a, b = rng.randint(2, 999), rng.randint(2, 999)
                question, value = f"What is {a} + {b}?", a + b
            elif kind < 0.68:
                a = rng.randint(10, 999)
                b = rng.randint(2, min(a - 1, 999))
                question, value = f"What is {a} - {b}?", a - b
            elif kind < 0.88:
                a, b = rng.randint(2, 99), rng.randint(2, 19)
                question, value = f"What is {a} * {b}?", a * b
            elif kind < 0.96:
                b = rng.randint(2, 19)
                value = rng.randint(2, 99)
                question, value = f"What is {b * value} / {b}?", value
            else:
                a, b, c = rng.randint(12, 99), rng.randint(2, 9), rng.randint(2, 9)
                question, value = f"What is {a} + {b} * {c}?", a + b * c
            items.append((question, value))
        made += 1
        yield {"items": items}


def iter_rows(source: dict) -> Iterator[dict]:
    if source.get("synthetic") == "arithmetic":
        yield from arithmetic_rows(source["max_docs"], 20261127)
        return
    path = download(source)
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=512):
        cols = batch.to_pydict()
        n = len(next(iter(cols.values())))
        for i in range(n):
            yield {k: cols[k][i] for k in cols}


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def build_corpus(target_tokens: int, seed: int) -> None:
    os.makedirs(CORPUS_DIR, exist_ok=True)
    rng = random.Random(seed)
    seen: Dict[str, str] = {}
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_tokens": target_tokens,
        "sources": [],
        "filters": [
            "unicode NFKC normalisation",
            "control character + whitespace normalisation",
            "length bounds 120..20000 chars",
            "alphabetic ratio >= 0.55",
            "explicit-content term blocklist",
            "degenerate repetition rejection",
            "exact-duplicate removal (sha1 of normalised text)",
        ],
    }

    all_docs: List[dict] = []
    for src in SOURCES:
        budget = int(target_tokens * src["weight"])
        got_tokens, used, dropped = 0, [], {}
        started = time.time()
        # Arithmetic and QA rows are digit-heavy on purpose; the general
        # alphabetic-ratio floor would throw most of them away.
        alpha_floor = 0.3 if src["format"] in ("math", "qa", "drill") else 0.55
        try:
            for row in iter_rows(src):
                if got_tokens >= budget or len(used) >= src["max_docs"]:
                    break
                raw = fmt_doc(src, row)
                if not raw:
                    dropped["malformed"] = dropped.get("malformed", 0) + 1
                    continue
                text = normalize(raw)
                ok, reason = quality_ok(text, alpha_floor)
                if not ok:
                    dropped[reason] = dropped.get(reason, 0) + 1
                    continue
                digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
                if digest in seen:
                    dropped["duplicate"] = dropped.get("duplicate", 0) + 1
                    continue
                seen[digest] = src["id"]
                used.append({"text": text, "source": src["id"], "domain": src["domain"]})
                got_tokens += approx_tokens(text)
        except Exception as exc:  # noqa: BLE001
            log(f"{src['id']}: download/parse failed: {exc}")
            report["sources"].append(
                {
                    "id": src["id"],
                    "hf_id": src.get("hf_id", "generated locally"),
                    "license": src["license"],
                    "license_url": src["license_url"],
                    "domain": src["domain"],
                    "status": "failed",
                    "error": str(exc),
                }
            )
            continue

        all_docs.extend(used)
        chars = sum(len(d["text"]) for d in used)
        report["sources"].append(
            {
                "id": src["id"],
                "hf_id": src.get("hf_id", "generated locally"),
                "license": src["license"],
                "license_url": src["license_url"],
                "domain": src["domain"],
                "status": "ready" if used else "empty",
                "docs": len(used),
                "chars": chars,
                "approx_tokens": got_tokens,
                "dropped": dropped,
                "weight": src["weight"],
                "download_seconds": round(time.time() - started, 1),
            }
        )
        log(f"{src['id']}: {len(used)} docs, ~{got_tokens/1e6:.2f}M tokens")

    rng.shuffle(all_docs)
    # Deterministic split on the document digest so val never leaks into train.
    train_fh = open(os.path.join(CORPUS_DIR, "train.jsonl"), "w", encoding="utf-8")
    val_fh = open(os.path.join(CORPUS_DIR, "val.jsonl"), "w", encoding="utf-8")
    n_train = n_val = 0
    for doc in all_docs:
        digest = hashlib.sha1(doc["text"].encode("utf-8")).hexdigest()
        is_val = int(digest[:4], 16) % 50 == 0
        (val_fh if is_val else train_fh).write(json.dumps(doc, ensure_ascii=False) + "\n")
        if is_val:
            n_val += 1
        else:
            n_train += 1
    train_fh.close()
    val_fh.close()

    report["totals"] = {
        "docs": len(all_docs),
        "train_docs": n_train,
        "val_docs": n_val,
        "chars": sum(len(d["text"]) for d in all_docs),
        "approx_tokens": sum(approx_tokens(d["text"]) for d in all_docs),
    }
    with open(os.path.join(CORPUS_DIR, "provenance.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    log(f"corpus ready: {n_train} train / {n_val} val docs -> {CORPUS_DIR}")


def train_tokenizer(vocab_size: int, corpus_dir: str = CORPUS_DIR, out_dir: str = None) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    corpus = os.path.join(corpus_dir, "train.jsonl")
    if not os.path.exists(corpus):
        raise SystemExit(f"{corpus} is missing: run the corpus stage first")

    def texts() -> Iterator[str]:
        with open(corpus, "r", encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)["text"]

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=False,
    )
    log(f"training BPE tokenizer (vocab {vocab_size}) ...")
    tok.train_from_iterator(texts(), trainer=trainer, length=None)

    out_dir = out_dir or os.path.join(DATA_DIR, "tokenizer")
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "tokenizer.raw.json")
    tok.save(raw_path)

    with open(raw_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    vocab = raw["model"]["vocab"]
    raw_merges = raw["model"]["merges"]
    # Older tokenizers builds serialise merges as pairs; the browser runtime
    # expects "a b" strings.
    merges = [" ".join(m) if isinstance(m, list) else m for m in raw_merges]
    exported = {
        "format": "pari-bpe-v1",
        "description": "Byte-level BPE tokenizer trained from scratch on the PARI corpus.",
        "vocab_size": len(vocab),
        "special_tokens": {"pad": vocab["<pad>"], "unk": vocab["<unk>"], "bos": vocab["<bos>"], "eos": vocab["<eos>"]},
        "vocab": vocab,
        "merges": merges,
    }
    with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as fh:
        json.dump(exported, fh, ensure_ascii=False)
    log(f"tokenizer exported: {len(vocab)} tokens, {len(merges)} merges")


def tokenize_corpus(corpus_dir: str = CORPUS_DIR, token_dir: str = TOKEN_DIR) -> None:
    from tokenizers import Tokenizer as _T

    tok_path = os.path.join(corpus_dir, "..", "tokenizer", "tokenizer.json")
    del tok_path
    meta_path = os.path.join(os.path.dirname(token_dir.rstrip("/")), "tokenizer", "tokenizer.json")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    raw = _T.from_file(os.path.join(os.path.dirname(token_dir.rstrip("/")), "tokenizer", "tokenizer.raw.json"))
    eos = meta["special_tokens"]["eos"]
    os.makedirs(token_dir, exist_ok=True)

    stats = {}
    for split in ("train", "val"):
        src = os.path.join(corpus_dir, f"{split}.jsonl")
        out = os.path.join(token_dir, f"{split}.bin")
        n_tokens = 0
        with open(src, "r", encoding="utf-8") as fh, open(out, "wb") as fo:
            for line in fh:
                ids = raw.encode(json.loads(line)["text"], add_special_tokens=False).ids
                # uint16 little-endian is safe because vocab_size <= 65536
                foil = [i for i in ids if i < 65536] + [eos]
                fo.write(array.array("H", foil).tobytes())
                n_tokens += len(foil)
        stats[split] = {"tokens": n_tokens, "bytes": os.path.getsize(out)}
        log(f"{split}: {n_tokens/1e6:.2f}M tokens -> {out}")

    with open(os.path.join(corpus_dir, "provenance.json"), "r", encoding="utf-8") as fh:
        prov = json.load(fh)
    prov["tokenizer"] = {
        "vocab_size": meta["vocab_size"],
        "path": os.path.relpath(meta_path),
    }
    prov["tokens"] = stats
    with open(os.path.join(token_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(prov, fh, indent=2)
    log("tokenized shards ready")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["corpus", "tokenizer", "tokenize", "all"])
    ap.add_argument("--target-tokens", type=int, default=3_000_000)
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--data-root", default=DATA_DIR, help="directory that holds corpus/, tokenizer/ and tokens/")
    args = ap.parse_args()

    corpus_dir = os.path.join(args.data_root, "corpus")
    tok_dir = os.path.join(args.data_root, "tokenizer")
    token_dir = os.path.join(args.data_root, "tokens")

    if args.stage in ("corpus", "all"):
        build_corpus(args.target_tokens, args.seed)
    if args.stage in ("tokenizer", "all"):
        train_tokenizer(args.vocab_size, corpus_dir, tok_dir)
    if args.stage in ("tokenize", "all"):
        tokenize_corpus(corpus_dir, token_dir)


if __name__ == "__main__":
    main()
