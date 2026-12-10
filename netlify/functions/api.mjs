/**
 * PARI HTTP API — a Netlify Function.
 *
 * Routes (the site's origin is the base URL, so the same code works on the
 * Netlify domain, a deploy preview or a custom domain):
 *
 *   GET  /api/health                 model + store status, no key needed
 *   POST /api/keys                   create a key (returns the secret once)
 *   GET  /api/keys                   the key's own metadata (Bearer)
 *   POST /api/keys/revoke            revoke the presented key (Bearer)
 *   POST /api/chat/completions       OpenAI-shaped chat completion (Bearer)
 *
 * Inference is PARI's own ONNX graph on ONNX Runtime WebAssembly (see
 * lib/pari.mjs). There is no upstream model provider: an unavailable model is a
 * 503, never a synthesised answer.
 */

import { generate, buildPrompt, boot, findFile } from './lib/pari.mjs';
import { authorize, createKey, publicRecord, revokeKey, storeBackend } from './lib/keys.mjs';

const CORS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'Authorization, Content-Type',
  'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
};

function json(body, status = 200) {
  return new Response(JSON.stringify(body, null, 2), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', ...CORS },
  });
}

function fail(status, message) {
  return json({ error: { message, status } }, status);
}

/** Base URL of this deployment, derived from the request, never hardcoded. */
function baseUrl(request) {
  const url = new URL(request.url);
  const proto = request.headers.get('x-forwarded-proto') ?? url.protocol.replace(':', '');
  const host = request.headers.get('x-forwarded-host') ?? request.headers.get('host') ?? url.host;
  return `${proto}://${host}`;
}

async function readJson(request) {
  if (!request.body) return {};
  const text = await request.text();
  if (!text.trim()) return {};
  try {
    return JSON.parse(text);
  } catch {
    throw new Error('The request body must be valid JSON.');
  }
}

function clamp(value, min, max, fallback) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

async function health(request) {
  const base = baseUrl(request);
  let model = null;
  try {
    const loaded = await boot();
    model = {
      id: `${loaded.card.name}-${loaded.card.version}`,
      parameters: loaded.card.parameters,
      architecture: loaded.card.architecture,
      context_window: loaded.card.context_window,
      vocab_size: loaded.card.vocab_size,
      quantization: loaded.card.quantization ?? 'float32',
      weights: loaded.onnxPath.split('/').pop(),
      session_load_ms: loaded.loadMs,
      runtime: 'onnxruntime-web (wasm)',
    };
  } catch (error) {
    model = { error: error instanceof Error ? error.message : String(error) };
  }
  return json({
    ok: Boolean(model && !model.error),
    service: 'pari-api',
    base_url: base,
    endpoints: {
      health: `${base}/api/health`,
      create_key: `${base}/api/keys`,
      revoke_key: `${base}/api/keys/revoke`,
      chat_completions: `${base}/api/chat/completions`,
    },
    key_store: await storeBackend(),
    model,
  });
}

async function completions(request) {
  const auth = await authorize(request.headers.get('authorization'));
  if (!auth.ok) return fail(auth.status, auth.error);

  let body;
  try {
    body = await readJson(request);
  } catch (error) {
    return fail(400, error.message);
  }

  const messages = Array.isArray(body.messages) ? body.messages : null;
  const prompt = typeof body.prompt === 'string' ? body.prompt : null;
  if (!messages?.length && !prompt) {
    return fail(400, 'Provide either "messages" (chat array) or "prompt" (string).');
  }

  const { text: promptText, mode } = buildPrompt({
    messages: messages?.map((m) => ({ role: m?.role === 'assistant' ? 'assistant' : 'user', content: String(m?.content ?? '') })) ?? [],
    prompt,
    mode: body.mode === 'qa' || body.mode === 'continuation' ? body.mode : undefined,
  });
  if (!promptText.trim()) return fail(400, 'The prompt is empty.');

  let result;
  try {
    result = await generate({
      prompt: promptText,
      maxTokens: clamp(body.max_tokens ?? body.max_completion_tokens, 1, 220, 120),
      temperature: clamp(body.temperature, 0.01, 2, 0.8),
      topP: clamp(body.top_p, 0.05, 1, 0.92),
      topK: clamp(body.top_k, 0, 4096, 40),
      repetitionPenalty: clamp(body.repetition_penalty, 1, 2, 1.15),
    });
  } catch (error) {
    return fail(503, `PARI could not run in this deployment: ${error instanceof Error ? error.message : String(error)}`);
  }

  return json({
    id: `chatcmpl_${Date.now().toString(36)}`,
    object: 'chat.completion',
    created: Math.floor(Date.now() / 1000),
    model: result.model,
    choices: [
      {
        index: 0,
        message: { role: 'assistant', content: result.text },
        finish_reason: result.finish_reason === 'eos' ? 'stop' : 'length',
      },
    ],
    usage: {
      prompt_tokens: result.prompt_tokens,
      completion_tokens: result.completion_tokens,
      total_tokens: result.prompt_tokens + result.completion_tokens,
    },
    pari: {
      prompt_mode: mode,
      inference_ms: result.inference_ms,
      tokens_per_second: result.tokens_per_second,
      key: publicRecord(auth.record),
    },
  });
}

export default async function handler(request) {
  if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: CORS });

  const path = new URL(request.url).pathname.replace(/^\/api(\/v1)?/, '').replace(/\/+$/, '') || '/';

  try {
    if (path === '/health' && request.method === 'GET') return await health(request);

    if (path === '/keys' && request.method === 'POST') {
      let body;
      try {
        body = await readJson(request);
      } catch (error) {
        return fail(400, error.message);
      }
      const created = await createKey({ label: body.label, dailyLimit: clamp(body.daily_limit, 1, 5000, 200) });
      return json(
        {
          key: created.key,
          ...publicRecord(created.record),
          notice: 'Store this key now — only its hash is kept, so it cannot be shown again.',
          usage: {
            url: `${baseUrl(request)}/api/chat/completions`,
            curl: `curl -s ${baseUrl(request)}/api/chat/completions -H "Authorization: Bearer ${created.key}" -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"What is 47 * 12?"}]}'`,
          },
        },
        201,
      );
    }

    if (path === '/keys' && request.method === 'GET') {
      const auth = await authorize(request.headers.get('authorization'));
      if (!auth.ok) return fail(auth.status, auth.error);
      return json({ key: publicRecord(auth.record), base_url: baseUrl(request) });
    }

    if (path === '/keys/revoke' && request.method === 'POST') {
      const result = await revokeKey(request.headers.get('authorization'));
      if (!result.ok) return fail(result.status, result.error);
      return json({ revoked: true, key: publicRecord(result.record) });
    }

    if ((path === '/chat/completions' || path === '/completions') && request.method === 'POST') {
      return await completions(request);
    }

    return fail(404, `No route for ${request.method} ${new URL(request.url).pathname}.`);
  } catch (error) {
    console.error('[pari-api] unhandled error', error);
    return fail(500, error instanceof Error ? error.message : 'Unexpected server error.');
  }
}

export { findFile };
