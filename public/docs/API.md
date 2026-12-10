# PARI API

The hosted API runs the same exported ONNX graph as the browser app, on ONNX
Runtime's WebAssembly backend inside a Netlify Function. Every token is produced
by PARI's own weights. There is no upstream model provider, and if the weights
cannot be loaded the endpoint answers `503` instead of inventing text.

## Base URL

The base URL is whatever origin serves the site, with `/api` appended:

```
https://<your-site-domain>/api
```

It is not hardcoded anywhere. The app's **API** page prints the exact base URL
for the deployment you have open (`window.location.origin` + `/api`), and
`GET /api/health` echoes it back as `base_url`. The same instructions therefore
work on a deploy preview, the production domain or a custom domain.

## Authentication

Every completion and key-management call takes a bearer API key:

```
Authorization: Bearer pari_sk_…
```

Create keys on the app's **API** page, or with `POST /api/keys`. The server keeps
only a salted SHA-256 hash, so:

- the secret is returned exactly once, at creation;
- a lost key cannot be recovered, revoke it and create a new one;
- revocation takes effect on the next request.

Each key has a daily request limit (default 200) that the function counts.

## Endpoints

### `GET /api/health`

No authentication. Returns the model that is really loaded, the runtime, the key
store backend and the deployment's base URL.

```json
{
  "ok": true,
  "service": "pari-api",
  "base_url": "https://example.netlify.app",
  "endpoints": { "chat_completions": "https://example.netlify.app/api/chat/completions" },
  "key_store": "blobs",
  "model": {
    "id": "pari-base-v2",
    "parameters": 8691840,
    "architecture": "decoder-only transformer",
    "context_window": 256,
    "vocab_size": 4096,
    "quantization": "int8",
    "runtime": "onnxruntime-web (wasm)"
  }
}
```

### `POST /api/keys`

No authentication. Request body (optional):

```json
{ "label": "laptop script", "daily_limit": 200 }
```

`201` response, the only time the secret is visible:

```json
{
  "key": "pari_sk_…",
  "id": "key_…",
  "label": "laptop script",
  "prefix": "pari_sk_1a2b3c",
  "created_at": "2026-11-27T13:04:00.000Z",
  "daily_limit": 200,
  "usage": { "url": "…/api/chat/completions", "curl": "curl …" }
}
```

### `GET /api/keys`

Bearer key. Returns that key's metadata and usage counters.

### `POST /api/keys/revoke`

Bearer key. Revokes the presented key.

```json
{ "revoked": true, "key": { "revoked_at": "2026-11-27T13:10:00.000Z", "…": "…" } }
```

### `POST /api/chat/completions`

Bearer key. OpenAI-shaped request and response.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `messages` | array |, | `[{ "role": "user" \| "assistant", "content": "…" }]` |
| `prompt` | string |, | Alternative to `messages` |
| `max_tokens` | number | 120 | Capped at 220 by the function |
| `temperature` | number | 0.8 | 0.01–2 |
| `top_p` | number | 0.92 | 0.05–1 |
| `top_k` | number | 40 | 0–4096 |
| `repetition_penalty` | number | 1.15 | 1–2 |
| `mode` | string | auto | `chat`, `qa` or `continuation`; auto uses `continuation` for a request that starts with write, compose or tell me a story, and `chat` otherwise |

```bash
curl -s "$BASE/chat/completions" \
  -H "Authorization: Bearer $PARI_KEY" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is a river?"}],"max_tokens":100}'
```

```json
{
  "id": "chatcmpl_…",
  "object": "chat.completion",
  "model": "pari-base-v2",
  "choices": [
    {
      "index": 0,
      "message": { "role": "assistant", "content": "A river is …" },
      "finish_reason": "length"
    }
  ],
  "usage": { "prompt_tokens": 9, "completion_tokens": 100, "total_tokens": 109 },
  "pari": { "prompt_mode": "chat", "inference_ms": 4210, "tokens_per_second": 23.7 }
}
```

`finish_reason` is `stop` when the model emitted its end-of-sequence token and
`length` when it hit `max_tokens` or the context window.

Errors are JSON: `{ "error": { "message": "…", "status": 401 } }` with status
`400` (bad request), `401` (missing/unknown/revoked key), `429` (daily quota) or
`503` (weights unavailable in that deployment).

## OpenAI-compatible client

```python
from openai import OpenAI

client = OpenAI(base_url="https://<your-site>/api", api_key="pari_sk_…")
reply = client.chat.completions.create(
    model="pari",
    messages=[{"role": "user", "content": "What is a river?"}],
)
print(reply.choices[0].message.content)
```

## Local development

`npm run dev` serves the static app only, so `/api` is not present and the API
page will say so. To run the function locally, use Netlify's CLI:

```bash
npm install
npx netlify dev          # serves the site and /api on one origin
```

`npm test` exercises the function directly (`tests/api.test.mjs`): it creates a
key, calls the endpoint without one (401), with a forged one (401), generates
tokens with the real weights, reads the key's usage, revokes it and asserts the
same key now fails.

## Deployment notes

- `netlify.toml` maps `/api/*` to the function before the single-page fallback,
  and includes the ONNX graph, the model JSON files and the ONNX Runtime wasm
  binaries in the function bundle.
- Keys live in Netlify Blobs when the runtime provides it. If Blobs cannot be
  reached the function falls back to a per-instance temporary store and
  `/api/health` reports `"key_store": "file"`, so nobody is told that keys are
  durable when they are not.
- The first request after a cold start loads the weights, which takes a few
  seconds; later requests reuse the warm session.

## Honest limits

- The hosted API answers from the model alone. Browser-side retrieval of the
  knowledge index is not available to the endpoint; send context in the prompt
  if you want it.
- This is a small model: short answers, simple questions, and statements that
  can be wrong. It is not a general assistant.
- API responses are `no-store` and requests are not logged with their key
  material; only per-key counters (day, count, last use) are stored.
