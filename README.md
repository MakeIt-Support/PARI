# PARI

PARI is an independent decoder-only language model with its own tokenizer,
architecture, training pipeline, weights and inference engine. This repository
has the model, the code that trained it, a chat application that runs the model
entirely on the visitor's device, and a small HTTP API that serves the same
weights from the site's own function.

There is no external AI inference service in this project. After the weights are
downloaded once, browser inference works offline. Two optional network calls
exist and both are off until the user asks for them: the weight download, and
the live web search tool.

---

## What is in this repository

| Piece | Where | What it is |
| --- | --- | --- |
| Architecture | `training/model.py` | Decoder-only Transformer: token embeddings, RoPE, multi-head causal attention, LayerNorm, residuals, feed-forward blocks, tied LM head |
| Weights | `public/weights/pari-base-v3.onnx` | 8,691,840 parameters, int8, exported from the trained checkpoint |
| Tokenizer | `public/weights/tokenizer.json`, `src/engine/tokenizer.ts` | Byte-level BPE, 4,096 tokens; the browser implementation is checked against the Python tokenizer id by id |
| Data pipeline | `training/prepare_data.py`, `training/rebalance.py`, `training/make_chat_data.py` | Download, clean, dedupe, provenance, fixed mixture, tokenizer training, tokenisation, instruction shard |
| Training | `training/train.py` | Two stages: a mixed base pass, then an instruction pass. Random initialisation, resume, time budget, checkpoints |
| Scoring | `training/score.py` | Fixed 12 prompt probes plus per family held out loss, with a compare mode |
| Export | `training/export_onnx.py` | ONNX export, PyTorch parity check, int8 quantisation, model card |
| App | `src/app.ts`, `src/ui/*`, `src/styles.css` | Chat, history search, projects, settings, model dashboard, knowledge view, API console |
| Tools | `src/tools/calculator.ts`, `src/tools/websearch.ts` | Exact arithmetic and live Wikipedia lookup |
| Knowledge | `knowledge/build_knowledge.py`, `src/knowledge/index.ts` | Offline index of licensed public text, BM25 retrieval with source labels |
| API | `netlify/functions/*` | OpenAI shaped chat completions on ONNX Runtime WASM, hashed keys, revocation, per key daily limits |
| Landing page | `public/landing.html` | Hand written HTML, CSS and inline SVG; numbers read from the model card and the score report |

## Measured results

Every number below comes from a file this repository produced: the training
logs, `public/weights/model-card.json`, `public/weights/score.json` and
`public/weights/evaluation.json`.

| Metric | Value |
| --- | --- |
| Parameters | 8,691,840 |
| Base stage | 2,400 steps, 9,830,400 tokens, batch 16 × 256 context |
| Base stage held out loss | 3.0924 at the last step (perplexity 22.03) |
| Instruction stage | 450 steps, 1,843,200 tokens, started from the base weights |
| Instruction stage held out loss | 3.5736 (perplexity 35.6) on chat text |
| Tokens processed in total | 11,673,600 |
| Wall clock | 5,880 s base + 867 s instruction stage, 2 vCPU, about 1,714 and 2,126 tokens/s |
| Held out loss, separate evaluation | 3.3762 over 51,200 tokens (perplexity 29.26) |
| Probe score | 3 of 12 fixed prompts (score 0.4352) |
| Base only probe score | 1 of 12 (score 0.3770) |
| Vocabulary | 4,096 byte level BPE tokens |
| Context window | 256 tokens |
| ONNX file | 10.24 MB int8, 40.14 MB before quantisation |
| ONNX vs PyTorch, fp32 prefill | max logit error 8.6e-06 |
| ONNX vs PyTorch, int8 | max logit error 0.295 prefill, 0.176 cached step, 100% top 1 agreement |
| Initialisation | random for the base stage, no distillation |

The instruction stage is a real trade. It improves the instruction families and
the probe score, and it costs a little on stories and word problems:

| Validation family | Base loss | Instruction loss |
| --- | --- | --- |
| alpaca | 3.4451 | 3.2788 |
| dolly-15k | 3.9280 | 3.8157 |
| pari-curated | 4.1741 | 4.0461 |
| squad | 3.7777 | 3.9450 |
| wikipedia-simple | 4.0003 | 4.0707 |
| gsm8k | 2.8396 | 3.2544 |
| tinystories | 2.9206 | 3.1154 |

`public/weights/evaluation.json` holds raw, uncurated samples, including
failures. The model is small: it writes short English, often follows the reply
shape, and it is not reliable for facts. That is why the app shows a retrieved
passage and uses a calculator for arithmetic.

## Data mixture

`training/rebalance.py` builds the v3 corpus from the downloaded sources plus a
small hand written conversation set in `training/curated/`. Documents are kept
whole; only how many are taken from each source changes.

| Source | Share | Domain | Licence |
| --- | --- | --- | --- |
| `wikimedia/wikipedia` (simple) | 26.7% | encyclopedia | CC BY-SA 3.0 / GFDL |
| `tatsu-lab/alpaca` | 18.8% | instructions | Apache-2.0 |
| `roneneldan/TinyStories` | 18.3% | short narrative | CDLA-Sharing-1.0 |
| `rajpurkar/squad` | 13.4% | reading comprehension | CC BY-SA 4.0 |
| `databricks/databricks-dolly-15k` | 13.3% | instructions | CC BY-SA 3.0 |
| `openai/gsm8k` | 8.0% | maths word problems | MIT |
| arithmetic drills, generated here | 1.5% | exact sums | CC0 |
| hand written conversation set | 0.1% | conversation | written for this project |

50,856 training documents and 1,404 held out documents, tokenised to 12.53M
training tokens and 0.35M validation tokens. The earlier corpus gave 34% of its
budget to TinyStories and 6% to drills, and the model answered most prompts by
starting another story or worksheet. That is the reason for the rebalance stage.

Processing: Unicode NFKC normalisation, control character removal, length and
alphabetic ratio filters (loosened for digit heavy sources), an explicit content
blocklist, degenerate repetition rejection, and exact duplicate removal by
SHA-1. The split uses a hash of the document text, so the same document cannot
appear in both shards.

## Prompt formats

The corpus is written in the shapes the app sends, and the prompt copies them
literally:

- `### Instruction:` / `### Context:` / `### Response:` for chat and for
  questions that use a retrieved passage;
- plain continuation for a request that starts with "write", "compose" or "tell
  me a story";
- `Question:` / `Answer:` appears inside SQuAD and GSM8K documents.

The app switches to continuation only for creative requests. Greetings do not
trigger retrieval, and a query with a single common word does not pull in an
article. Generation stops when the model starts a new example header, repeats
itself, or emits the broken arithmetic markup.

## What the app has

- Chat with streaming tokens, stop, copy and regenerate.
- Local history in IndexedDB, search across all chats, rename and delete.
- Projects: create one, move a chat into it, rename or delete it. Deleting a
  project keeps its chats.
- Settings: sampling, max tokens, knowledge passages, web search, theme, auto
  load, unload, delete history.
- Model view: measured training and inference numbers, loss curve, data table,
  tokenizer inspector.
- Knowledge view: search the shipped index, add your own documents.
- API view: create and revoke keys, correct base URL for the deployment in use.
- Web search: a real live Wikipedia lookup, off by default, with the article
  opening shown and linked. Nothing is sent except the search words.
- Calculator: exact arithmetic, computed locally, never sent to the model.
- Light theme by default, dark theme on request.

The button labelled "Train PARI" on the first screen imports the model weights
on the device and runs a warm up pass. It does not train the network in the
browser: training needs PyTorch and takes about two hours on a CPU. The
`Train PARI yourself` section on the landing page gives the commands.

## Publish it on Netlify

```bash
npm install
npm run build
```

Connect the repository in the Netlify dashboard, or run
`npx netlify deploy --prod`. `netlify.toml` sets the build command, the publish
folder, the API routes, cache headers for `/weights` and `/knowledge`, and the
files the API function needs. The weight file is about 10 MB, well inside the
site asset limits.

To train a new version:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r training/requirements.txt
python training/prepare_data.py corpus --target-tokens 14000000
python training/rebalance.py
python training/prepare_data.py tokenizer --data-root training/data/v3 --vocab-size 4096
python training/prepare_data.py tokenize --data-root training/data/v3
python training/train.py --config training/configs/pari-base-v3.json --time-budget 9000
python training/make_chat_data.py
python training/train.py --config training/configs/pari-chat-v3.json --init-from training/checkpoints/pari-base-v3/best.pt
python training/score.py --checkpoint training/checkpoints/pari-chat-v3/best.pt --name v3-chat
python training/export_onnx.py --checkpoint training/checkpoints/pari-chat-v3/best.pt --name pari-base --version v3 --quantize int8 --data-root training/data/v3
python training/evaluate.py --checkpoint training/checkpoints/pari-chat-v3/best.pt --data-root training/data/v3
```

`training/README.md` explains each stage, the scoring formula and the resume
options.

## Limits

- 8.7M parameters trained on 11.7M tokens is a small model. Expect short,
  simple answers and frequent mistakes.
- Facts come from retrieval, not from the weights. The knowledge index is
  Simple English Wikipedia plus any documents the user adds.
- Arithmetic goes to the calculator tool. The network predicts digits, it does
  not compute them.
- Web search depends on Wikipedia being reachable from the browser.
- The API function loads one ONNX session per warm instance; a cold start
  takes about a second.
