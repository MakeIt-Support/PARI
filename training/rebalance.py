#!/usr/bin/env python3
"""Rebuild the PARI corpus with a fixed data mixture.

Why this exists
---------------
The v2 corpus gave 34% of its budget to TinyStories and 6% to synthetic
arithmetic drills. In practice the model answered nearly every prompt by
continuing a children's story or starting another drill, so instruction and
conversation behaviour was crowded out.

This stage re-mixes documents that are already on disk (no new downloads) plus
a small hand-written conversation set in ``training/curated``. Targets are
character budgets per source, applied by deterministic down-sampling. Every
document is kept or dropped whole, so no text is rewritten.

    python rebalance.py            # writes training/data/v3/corpus/*.jsonl
    python rebalance.py --report   # show the mixture only

The output directory, counts and character totals are recorded in
``provenance.json`` next to the shards. Nothing here trains the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, "data", "corpus")
CURATED = os.path.join(HERE, "curated")
OUT_DIR = os.path.join(HERE, "data", "v3", "corpus")

# Character budgets for the v3 mixture. The v2 corpus is ~56M characters with
# 34% stories and 6% drills; this keeps most of the instruction, QA, maths and
# encyclopaedic text and cuts the two sources that dominated the output style.
TARGETS = {
    "tinystories": 7_500_000,      # was 18.7M (34% of the corpus)
    "wikipedia-simple": 11_000_000,  # keep everything available
    "alpaca": 8_000_000,           # keep everything available
    "dolly-15k": 5_500_000,        # keep everything available
    "squad": 5_600_000,            # keep everything available
    "gsm8k": 3_400_000,            # keep everything available
    "arithmetic-drills": 600_000,  # was 3.4M; arithmetic is answered by the calculator tool
    "pari-curated": 400_000,       # hand-written conversation set
}

# Minimum characters per source document. Short curated answers (single line
# replies) are real training text, so the length floor is lowered for them only.
MIN_CHARS = {"pari-curated": 20}


def log(message: str) -> None:
    print(f"[rebalance] {message}", flush=True)


def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pack(rows: list[dict], budget: int) -> list[dict]:
    """Take documents in a shuffled (hash) order until the budget is full.

    Ordering by a hash of the text keeps the selection deterministic and avoids
    taking only the alphabetically first documents of a source.
    """
    ordered = sorted(rows, key=lambda r: hashlib.sha1(r["text"].encode("utf-8")).hexdigest())
    out, chars = [], 0
    for row in ordered:
        if chars >= budget:
            break
        out.append(row)
        chars += len(row["text"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="print the resulting mixture and exit")
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()

    if not os.path.exists(os.path.join(SRC_DIR, "train.jsonl")):
        raise SystemExit("run `prepare_data.py corpus` first")

    train_all = read_jsonl(os.path.join(SRC_DIR, "train.jsonl"))
    val_all = read_jsonl(os.path.join(SRC_DIR, "val.jsonl"))

    by_source: dict[str, list[dict]] = {}
    for row in train_all:
        by_source.setdefault(row["source"], []).append(row)

    for name in sorted(os.listdir(CURATED)) if os.path.isdir(CURATED) else []:
        if not name.endswith(".jsonl"):
            continue
        rows = read_jsonl(os.path.join(CURATED, name))
        for row in rows:
            row.setdefault("source", "pari-curated")
            row.setdefault("domain", "conversation / hand written")
        by_source.setdefault("pari-curated", []).extend(rows)

    selected: list[dict] = []
    report = {"mixture": [], "source_available": {}}
    for source, budget in TARGETS.items():
        rows = by_source.get(source, [])
        floor = MIN_CHARS.get(source, 120)
        rows = [r for r in rows if len(r["text"]) >= floor]
        picked = pack(rows, budget)
        report["source_available"][source] = {
            "docs_available": len(rows),
            "chars_available": sum(len(r["text"]) for r in rows),
            "docs_selected": len(picked),
            "chars_selected": sum(len(r["text"]) for r in picked),
            "char_budget": budget,
        }
        selected.extend(picked)
        log(f"{source}: {len(picked):,} docs, {sum(len(r['text']) for r in picked)/1e6:.2f}M chars (budget {budget/1e6:.2f}M)")

    unknown = sorted(set(by_source) - set(TARGETS))
    if unknown:
        log(f"ignoring sources with no budget: {', '.join(unknown)}")

    total_chars = sum(len(r["text"]) for r in selected)
    for source, budget in TARGETS.items():
        got = report["source_available"][source]["chars_selected"]
        report["mixture"].append(
            {
                "id": source,
                "chars": got,
                "share": round(got / max(total_chars, 1), 4),
                "budget": budget,
            }
        )

    if args.report:
        print(json.dumps(report["mixture"], indent=2))
        return

    os.makedirs(args.out, exist_ok=True)
    # Deterministic split, using the same hash rule as prepare_data.py so a
    # document never appears in both shards.
    with open(os.path.join(args.out, "train.jsonl"), "w", encoding="utf-8") as train_fh, open(
        os.path.join(args.out, "val.jsonl"), "w", encoding="utf-8"
    ) as val_fh:
        n_train = n_val = 0
        for doc in selected:
            digest = hashlib.sha1(doc["text"].encode("utf-8")).hexdigest()
            target = val_fh if int(digest[:4], 16) % 50 == 0 else train_fh
            target.write(json.dumps(doc, ensure_ascii=False) + "\n")
            if target is val_fh:
                n_val += 1
            else:
                n_train += 1

    # Validation keeps every source so the fixed probes can report per-family
    # held-out loss. It is small on purpose: it is only for scoring.
    val_out = os.path.join(args.out, "val.jsonl")
    with open(val_out, "a", encoding="utf-8") as fh:
        existing = {hashlib.sha1(r["text"].encode("utf-8")).hexdigest() for r in selected}
        for row in val_all:
            if row["source"] not in TARGETS:
                continue
            digest = hashlib.sha1(row["text"].encode("utf-8")).hexdigest()
            if digest in existing:
                continue
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_val += 1

    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stage": "rebalance",
        "source_corpus": os.path.relpath(SRC_DIR, HERE),
        "targets_chars": TARGETS,
        "mixture": report["mixture"],
        "sources": [
            {
                "id": source,
                **report["source_available"][source],
                "share": next(m["share"] for m in report["mixture"] if m["id"] == source),
            }
            for source in TARGETS
        ],
        "totals": {
            "docs": len(selected),
            "chars": total_chars,
            "approx_tokens": total_chars // 4,
            "train_docs": n_train,
            "val_docs": n_val,
        },
        "note": (
            "Documents are re-mixed from the v2 corpus plus training/curated. No new "
            "downloads, no rewriting of text, deterministic hash split."
        ),
    }
    with open(os.path.join(args.out, "provenance.json"), "w", encoding="utf-8") as fh:
        json.dump(provenance, fh, indent=2)

    shares = ", ".join(f"{m['id']} {m['share']*100:.1f}%" for m in report["mixture"])
    log(f"wrote {n_train:,} train / {n_val:,} val docs, {total_chars/1e6:.2f}M chars")
    log(f"mixture: {shares}")


if __name__ == "__main__":
    main()
