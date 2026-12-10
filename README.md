# PARI

PARI is an independent decoder-only neural language model with its own tokenizer,
architecture, training pipeline, trained weights and inference engine. This
repository contains the model, the training code that produced it, a browser
application that runs the model entirely on the visitor's device, and a small
HTTP API that serves the same weights from the site's own function.

There is **no external AI inference API** in this project. No OpenAI, Gemini,
Anthropic, OpenRouter or paid inference service is called at runtime. After the
weights are downloaded once, browser inference works offline.

---

## What is actually in this repository

| Piece | Where | What it is |
| --- | --- | --- |
| Model architecture | `training/model.py` | Decoder-only Transformer: token embeddings, RoPE, multi-head causal self-attention, LayerNorm, residual connections, feed-forward blocks, tied LM head |
| Trained weights | `public/weights/pari-base-v2.onnx` | 8,691,840 parameters, int8-quantised, exported from the trained PyTorch checkpoint |
| Tokenizer | `public/weights/tokenizer.json`, `src/engine/tokenizer.ts` | Byte-level BPE, 4,096 tokens, trained on the corpus; the browser implementation is verified to produce byte-identical ids to the Python trainer |
| Training pipeline | `training/prepare_data.py`, `training/train.py`, `training/export_onnx.py`, `training/evaluate.py` | Data ingestion, dedupe, tokenisation, training from random init, checkpoint/resume, ONNX export + int8 quantisation, evaluation |
| Inference engine | `src/engine/model.ts`, `src/engine/generate.ts` | ONNX Runtime Web on WebGPU with a WASM fallback; KV-cache decoding, sampling, streaming, cancellation |
| Calculator tool | `src/tools/calculator.ts` | Deterministic arithmetic (shunting-yard parser, no `eval`) for questions a small network would only guess at |
| Knowledge system | `knowledge/build_knowledge.py`, `src/knowledge/index.ts` | Offline-built index of licensed public text, BM25 retrieval with relevance gating, source attribution, locally extendable |
| Application | `src/app.ts`, `src/ui/*` | Chat UI, conversation history, model dashboard, knowledge view, encoding tool, API console, settings |
| Hosted API | `netlify/functions/api.mjs`, `netlify/functions/lib/*` | OpenAI-shaped chat completions on ONNX Runtime WASM, hashed API keys with revocation and per-key daily limits |
| Landing page | `public/landing.html` | Hand-written HTML/CSS/SVG project page (no template, no image files) |

### Measured results of the shipped model

These numbers are copied from the training log, the model card and the
evaluation report that this repository generated. They are not estimates.

| Metric | Value |
| --- | --- |
| Parameters | 8,691,840 |
| Training steps | 1,700 (batch 16 × 256 context) |
| Training tokens processed | 6,963,200 |
| Training loss (mean of last 20 logged steps) | 3.348 |
| Best held-out loss during training | 3.377 at step 1,600 (perplexity 29.3) |
| Held-out loss, separate evaluation run | 3.473 over 51,200 tokens (perplexity 32.2) |
| Vocabulary | 4,096 byte-level BPE tokens |
| Context window | 256 tokens |
| ONNX weights | 10.24 MB int8 (40.14 MB before quantisation) |
| Training wall clock | 79 minutes on 2 of 4 vCPUs, 1,470 tokens/s |
| Initialisation | random (no pretrained weights, no distillation) |
| ONNX vs PyTorch, fp32 prefill | max logit error 7.2e-06 |
| ONNX vs PyTorch, int8 weights | max logit error 0.174, 100% top-1 token agreement |

Held-out loss above training loss is expected: the model saw the corpus less
than half a time, so it has not memorised it. Perplexity around 30 means the
model is often unsure between dozens of plausible next tokens — it is a genuine
but small language model, nowhere near frontier chatbot quality.
`public/weights/evaluation.json` contains raw, uncurated samples, including
failures.

---

## Architecture

```
tokens ─► token embedding (4096 × 320)
       ─► 6 × [ LayerNorm → causal self-attention (8 heads, RoPE) → residual
                LayerNorm → feed-forward (320→1280→320, GELU) → residual ]
       ─► LayerNorm ─► LM head (tied to embeddings) ─► next-token logits
```

Attention uses rotary position embeddings, a causal mask, and returns a KV cache
so the browser can decode one token at a time. The exported ONNX graph takes
`input_ids`, `past_k`, `past_v`, `pos_start` and `attn_mask`, and returns
`logits`, `present_k`, `present_v`. `training/export_onnx.py` checks cached vs
uncached decoding against PyTorch, then exports, quantises and re-checks the
quantised graph (including top-1 token agreement) before writing the model card.

## Training data and licences

The corpus was assembled deliberately — not by downloading "all datasets" — with
per-source budgets and filtering (`training/prepare_data.py`):

| Dataset | Domain | Licence | Documents used |
| --- | --- | --- | --- |
| `roneneldan/TinyStories` | English narrative / early reading | CDLA-Sharing-1.0 | 21,379 |
| `wikimedia/wikipedia` (`20231101.simple`) | General knowledge | CC BY-SA 3.0 / GFDL | 2,998 |
| `tatsu-lab/alpaca` | Instruction following | Apache-2.0 | 19,246 |
| `databricks/databricks-dolly-15k` | Conversational instructions | CC BY-SA 3.0 | 6,640 |
| `rajpurkar/squad` | Reading comprehension / QA | CC BY-SA 4.0 | 6,658 |
| `openai/gsm8k` | Mathematics word problems | MIT | 6,239 |
| `arithmetic-drills` (generated here) | Worked decimal arithmetic | CC0 (generated) | 7,939 |

69,696 training documents and 1,403 held-out documents, tokenised to 16.64M
training tokens and 0.35M validation tokens. The arithmetic source is generated
by plain Python (no model involved): every answer is computed, then written out
as `Question: … Answer: … = N. The answer is N.`

Processing: Unicode NFKC normalisation, control-character removal, length and
alphabetic-ratio filters (loosened for the digit-heavy maths and QA sources), an
explicit-content blocklist, degenerate-repetition rejection, and exact-duplicate
removal by SHA-1. A deterministic hash split keeps validation documents out of
training. `training/data/tokens/meta.json` records provenance and per-source
counts for every run.

The knowledge index uses Simple English Wikipedia (CC BY-SA 3.0 / GFDL); each
passage carries its article URL and licence in the UI.

## Prompt formats, and why they are literal

The corpus is written in two shapes, and the prompt uses the same literal
wording rather than an invented template:

- `Question: …` / `Answer:` for SQuAD, GSM8K and the arithmetic drills;
- `### Instruction:` / `### Context:` / `### Response:` for Alpaca and Dolly;
- plain continuation for TinyStories.

An earlier build used `Q: …` / `Answer:`, which the model had never seen; it
tended to continue with a fresh training example instead of an answer. The
current prompt uses `Question:` and generation stops when a new
`Question:`/`Instruction:` line appears, which is the model drifting rather than
answering. An evaluation sample showing that failure is kept in
`public/weights/evaluation.json`.

## The calculator is a tool, not a smarter network

A small transformer predicts digits; it does not add them. The evaluation probes
show this plainly — asked `What is 47 * 12?` the 8.7M model answers with the
right *shape* and the wrong number (757, then 1080 on another sample). So
arithmetic questions are routed to `src/tools/calculator.ts`, which parses the
expression and computes the exact value locally, and **that value is the answer**:
the model is not called for arithmetic turns, because calling it only produced a
confident wrong number next to the correct one. The reply bubble shows
`47 × 12 = 564` with a card explaining that the calculator, not the network,
answered it.

Supported: `+ - * / % ^`, parentheses, unary minus, decimals, and the ways people
phrase it ("what is 47 times 12", "120 divided by 7"). Anything that is not a
pure arithmetic expression is left to the model.

## Knowledge retrieval is not training

Retrieved passages are inserted into the prompt as context and shown as sources.
They never modify the weights, and the UI says so. Retrieval runs locally: BM25
over the loaded passages, with a title boost and a query-coverage filter, so
unrelated passages are dropped rather than forced into the prompt. The ranking is
lexical, and the interface says so. Users can add their own documents on the
Knowledge page; they are stored in IndexedDB and searched the same way.

## The hosted API

The app's **API** page prints the base URL for whatever origin is serving it
(`window.location.origin` + `/api`), creates keys, revokes them, sends a test
request and shows integration snippets. Nothing about the URL is hardcoded.

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| GET | `/api/health` | none | Loaded model, runtime, key-store backend, base URL |
| POST | `/api/keys` | none | Create a key (the secret is returned once) |
| GET | `/api/keys` | Bearer | The key's metadata and usage |
| POST | `/api/keys/revoke` | Bearer | Revoke the key |
| POST | `/api/chat/completions` | Bearer | Chat completion from PARI's weights |

```bash
curl -s "$BASE/chat/completions" \
  -H "Authorization: Bearer $PARI_KEY" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is a river?"}]}'
```

Keys are stored as salted SHA-256 hashes in Netlify Blobs (with an honest
`"key_store": "file"` fallback reported by `/api/health` when Blobs is
unavailable), checked in constant time, counted against a per-key daily limit and
revocable at any time. Full reference: [`public/docs/API.md`](public/docs/API.md).

The function runs the same ONNX graph on ONNX Runtime WebAssembly. It is not a
proxy to another model: if the weights cannot load, the endpoint returns `503`.

## The landing page

`public/landing.html` is a single hand-written page. It has no template, no CSS
framework, no icon pack, no stock photography and no image files at all — the
architecture diagram is inline SVG with explicit coordinates. Its metric cards
are filled by fetching the real `model-card.json` at load time, so it cannot drift
into invented numbers.

The page also states the honest qualifier: PARI is a neural network, so AI is
obviously involved in the project; what the page claims is narrower and
checkable — that the presentation was authored by hand, and that the weights come
from training on public corpora rather than from another model's outputs.

## Run locally

```bash
npm install
npm run dev          # http://localhost:3000 (static app; /api is not served)
npm run build        # production build into dist/
npm run preview      # serve the production build
npm test             # tokenizer parity, retrieval, artifacts, calculator, API

npx netlify dev      # optional: serves the site and /api on one origin
```

Requirements: Node 20+. The first load downloads the 10.2 MB int8 ONNX file
(cached in IndexedDB afterwards) and the ONNX Runtime WASM runtime from this
site's own `/ort` directory.

## Train and export PARI yourself

Training is separate from the website. Netlify hosts static files and one
inference function; it does not train neural networks.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install tokenizers numpy onnxruntime onnx

python training/prepare_data.py corpus --target-tokens 14000000
python training/prepare_data.py tokenizer --vocab-size 4096
python training/prepare_data.py tokenize

python training/train.py --config training/configs/pari-base-v2.json

python training/export_onnx.py --checkpoint training/checkpoints/pari-base-v2/best.pt \
  --name pari-base --version v2 --display-name "PARI Base" --quantize int8
python training/evaluate.py --checkpoint training/checkpoints/pari-base-v2/best.pt
```

`training/train.py` supports `--steps` (this session), `--time-budget` (stop
gracefully and resume later) and `--resume`. It writes `train.jsonl`, `best.pt`,
`last.pt` and `summary.json`. All training ran on CPU in this workspace; the
8.69M-parameter configuration ran at about 1,470 tokens/s on 2 vCPUs, so the
browser runtime, export and API do not need to change to train something larger
on a GPU.

## Deploy to Netlify

1. Push this folder to a Git host.
2. In Netlify: **Add new site → Import an existing project**, pick the repository.
3. Netlify reads `netlify.toml`: build `npm ci && npm run build`, publish `dist`,
   functions in `netlify/functions`.
4. No environment variables are required. Netlify Blobs is provisioned
   automatically for key storage; run `npm run build` first so
   `scripts/copy-ort.mjs` places the ONNX Runtime wasm files next to the function.

`/api/*` is redirected to the function before the single-page fallback. Weights
and knowledge shards get long-lived cache headers; API responses are `no-store`.

## Testing

```bash
npm test    # 31 tests
```

- `tests/tokenizer.test.mjs` — the browser BPE implementation must reproduce the
  Python tokenizer's ids exactly (19 fixture cases generated by the trainer).
- `tests/retrieval.test.mjs` — ranking, coverage gating, determinism, snippets.
- `tests/model-artifacts.test.mjs` — ONNX size and SHA-256 match the model card,
  parameter count is derivable from the config, tokenizer and model vocabularies
  agree, training metrics are self-consistent.
- `tests/calculator.test.mjs` — precedence, associativity, unary minus, rejection
  of invalid input, extraction from natural phrasing, exact formatting.
- `tests/api.test.mjs` — creates a key, calls the endpoint without one (401),
  with a forged one (401), generates real tokens through ONNX Runtime, reads the
  key's usage, revokes it and asserts the same key now fails.

Offline verification (`training/export_onnx.py`) checks cached vs uncached
decoding and ONNX vs PyTorch logits for prefill and one incremental step, for the
float graph and again after int8 quantisation.

Browser verification for this build (cloud Chrome, WebGPU backend): the int8
weights loaded (cached in IndexedDB on the second visit, so reloads are instant),
real tokens streamed at a measured 4.5–5.5 tok/s, retrieval supplied three
passages with titles and licences, arithmetic was answered exactly by the
calculator tool without a model call, and the prompt was reported as
`prompt 44/256`. The WASM fallback and mobile browsers were not exercised here;
the runtime selects WASM automatically when WebGPU session creation fails.

The same browser check exposed two defects that are now fixed: retrieval fired on
arithmetic questions (injecting unrelated passages that merely contained the
digits) and the app could start a second model load if a message arrived while
the first was still downloading.

The model's own answers to knowledge questions remain poor — in the check above
"Why is the sky blue?" produced an incoherent sentence, while the retrieved
excerpt was displayed and labelled as retrieved text rather than neural output.
That is the honest state of an 8.7M-parameter model at 0.42 epochs, and the UI
says so.

## Limitations, stated plainly

- PARI is an 8.69M-parameter model trained on ~7.0M tokens. It writes short,
  sometimes repetitive English and answers only simple questions. It is not
  comparable to GPT-4, Gemini or Claude, and the UI does not claim otherwise.
- Its arithmetic is unreliable by construction; that is why the calculator tool
  exists and why its result is labelled as the trustworthy one.
- It cannot follow multi-step instructions or hold long-range coherence: the
  context window is 256 tokens.
- Retrieval is lexical (BM25), not semantic embeddings, and it is a browser
  feature — the hosted API answers from the model alone.
- The A=1…Z=26 encoding module is an analysis tool, not a source of intelligence,
  and is never fed to the model.
- The hosted API runs on Netlify Functions: cold starts load the weights, so the
  first request after idle is slower than the next one.

## Licence notes

Source code in this repository is provided for use with the project. Training
data remains under the licences listed above; the model card records them per
source.
