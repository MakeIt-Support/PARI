#!/usr/bin/env python3
"""Regenerate the browser tokenizer fixture from the shipped tokenizer.

The fixture holds real token ids produced by the Python `tokenizers` BPE model.
The browser implementation must reproduce them exactly, so the ids are computed
here rather than typed by hand.

    python tests/make_tokenizer_fixture.py

Reads:  training/data/v3/tokenizer/tokenizer.raw.json
        tests/fixtures/tokenizer-cases.json (for the list of texts)
        public/weights/tokenizer.json (vocab size, report only)
Writes: tests/fixtures/tokenizer-cases.json
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "training/data/v3/tokenizer/tokenizer.raw.json")
SHIPPED = os.path.join(ROOT, "public/weights/tokenizer.json")
FIXTURE = os.path.join(HERE, "fixtures/tokenizer-cases.json")


def main() -> None:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(RAW)
    with open(FIXTURE, "r", encoding="utf-8") as fh:
        fixture = json.load(fh)
    with open(SHIPPED, "r", encoding="utf-8") as fh:
        shipped = json.load(fh)

    for case in fixture["cases"]:
        case["ids"] = tok.encode(case["text"], add_special_tokens=False).ids

    fixture["tokenizer"] = shipped.get("format", "pari-bpe-v1")
    fixture["vocab_size"] = shipped["vocab_size"]
    fixture["generated_by"] = "training/data/v3/tokenizer/tokenizer.raw.json (tokenizers BPE, ByteLevel)"
    with open(FIXTURE, "w", encoding="utf-8") as fh:
        json.dump(fixture, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(f"[fixture] {len(fixture['cases'])} cases regenerated against vocab {shipped['vocab_size']}")


if __name__ == "__main__":
    main()
