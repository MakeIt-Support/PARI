#!/usr/bin/env python3
"""Build PARI's shipped knowledge index.

Source: Simple English Wikipedia (CC BY-SA 3.0 / GFDL) via the Hugging Face
dataset `wikimedia/wikipedia` (config `20231101.simple`). Articles are cleaned,
chunked into ~700 character passages and written as static JSON shards under
public/knowledge/.

This index is retrieval context, not model training. Nothing built here changes
PARI's weights.

    python knowledge/build_knowledge.py --max-articles 2600 --max-chunks 5000
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from urllib.parse import quote

DATA_HF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training", "data", "hf")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "public", "knowledge")

HF_REPO = "wikimedia/wikipedia"
HF_FILE = "20231101.simple/train-00000-of-00001.parquet"
LICENSE = "CC BY-SA 3.0 / GFDL"

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
WS = re.compile(r"\s+")
SKIP_SECTIONS = ("references", "other websites", "related pages", "notes", "sources")


def clean(text: str) -> str:
    text = WS.sub(" ", text.replace("\n", " ")).strip()
    return text


def chunks_for(title: str, body: str, target: int = 700) -> list[str]:
    paragraphs = [clean(p) for p in body.split("\n") if clean(p)]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        low = para.lower().strip(" :")
        if any(low.startswith(s) for s in SKIP_SECTIONS) and len(para) < 40:
            continue
        for sentence in SENT_SPLIT.split(para):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(current) + len(sentence) + 1 <= target:
                current = f"{current} {sentence}".strip()
            else:
                if len(current) > 120:
                    chunks.append(current)
                current = sentence
    if len(current) > 120:
        chunks.append(current)
    return [f"{title} — {c}" if not c.startswith(title) else c for c in chunks]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-articles", type=int, default=2600)
    ap.add_argument("--max-chunks", type=int, default=5000)
    ap.add_argument("--shards", type=int, default=4)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(DATA_HF, exist_ok=True)
    path = hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset", cache_dir=DATA_HF)
    print(f"[knowledge] reading {path}", flush=True)

    docs: list[dict] = []
    pf = pq.ParquetFile(path)
    seen: set[str] = set()
    articles = 0

    for batch in pf.iter_batches(batch_size=256):
        cols = batch.to_pydict()
        for title, body in zip(cols["title"], cols["text"]):
            if len(docs) >= args.max_chunks or articles >= args.max_articles:
                break
            articles += 1
            body = body or ""
            if len(body) < 250:
                continue
            for idx, chunk in enumerate(chunks_for(title, body)):
                key = chunk[:160]
                if key in seen:
                    continue
                seen.add(key)
                docs.append(
                    {
                        "id": f"wiki-{len(docs):05d}",
                        "title": title,
                        "text": chunk,
                        "source": "Simple English Wikipedia",
                        "url": f"https://simple.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
                        + (f"#section-{idx}" if idx else ""),
                        "license": LICENSE,
                    }
                )
                if len(docs) >= args.max_chunks:
                    break
        if len(docs) >= args.max_chunks or articles >= args.max_articles:
            break

    if not docs:
        raise SystemExit("No knowledge documents were produced.")

    per_shard = (len(docs) + args.shards - 1) // args.shards
    shard_names: list[str] = []
    for i in range(args.shards):
        part = docs[i * per_shard : (i + 1) * per_shard]
        if not part:
            continue
        name = f"docs-{i:03d}.json"
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as fh:
            json.dump({"docs": part}, fh, ensure_ascii=False)
        shard_names.append(name)

    manifest = {
        "version": 1,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "sources": [
            {
                "id": "wikipedia-simple",
                "license": LICENSE,
                "url": "https://simple.wikipedia.org",
                "dataset": f"https://huggingface.co/datasets/{HF_REPO}",
                "docs": len(docs),
            }
        ],
        "docs": len(docs),
        "chunks": len(docs),
        "shards": shard_names,
        "note": "Retrieval context only. These passages are never described as neural training data and are not merged into PARI's weights.",
    }
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    size = sum(os.path.getsize(os.path.join(OUT_DIR, s)) for s in shard_names)
    print(f"[knowledge] {len(docs)} passages from {articles} articles, {size/1e6:.2f} MB in {len(shard_names)} shards", flush=True)
    print(f"[knowledge] manifest -> {os.path.join(OUT_DIR, 'manifest.json')}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
