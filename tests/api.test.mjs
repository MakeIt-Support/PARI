/**
 * End-to-end test of the hosted API function.
 *
 * The handler is called directly with real `Request` objects, and the chat
 * endpoint runs PARI's actual ONNX graph through ONNX Runtime in this process —
 * so a passing test means tokens were really generated, not that a stub replied.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { existsSync, readFileSync } from 'node:fs';

process.env.PARI_KEY_STORE = 'file';

// Use the weights file named by the shipped catalog, so this test always runs
// the model the site actually serves.
if (!process.env.PARI_WEIGHTS) {
  const catalog = JSON.parse(readFileSync('public/weights/models.json', 'utf8'));
  const weights = catalog.models[0].weights;
  if (!existsSync(`public/weights/${weights}`)) {
    throw new Error(`The model catalog names ${weights}, which is not on disk. Export it first.`);
  }
  process.env.PARI_WEIGHTS = weights;
}

const { default: handler } = await import('../netlify/functions/api.mjs');

const ORIGIN = 'http://localhost:8888';

function call(path, init = {}) {
  return handler(new Request(`${ORIGIN}${path}`, init));
}

let key = null;

test('health reports the real loaded model and a derived base URL', async () => {
  const res = await call('/api/health');
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.base_url, ORIGIN);
  assert.ok(body.model.parameters > 1_000_000, 'model parameters should be reported');
  assert.equal(body.model.vocab_size, 4096);
  assert.ok(!body.model.error, `model failed to load: ${body.model.error}`);
});

test('creating a key returns a secret exactly once', async () => {
  const res = await call('/api/keys', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ label: 'unit test' }),
  });
  assert.equal(res.status, 201);
  const body = await res.json();
  assert.match(body.key, /^pari_sk_[0-9a-f]{48}$/);
  assert.ok(body.usage.curl.includes(body.key));
  key = body.key;
});

test('chat completions rejects an unauthenticated call', async () => {
  const res = await call('/api/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages: [{ role: 'user', content: 'Hello' }] }),
  });
  assert.equal(res.status, 401);
});

test('chat completions rejects a forged key', async () => {
  const res = await call('/api/chat/completions', {
    method: 'POST',
    headers: { Authorization: `Bearer pari_sk_${'0'.repeat(48)}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages: [{ role: 'user', content: 'Hello' }] }),
  });
  assert.equal(res.status, 401);
});

test('chat completions generates tokens with PARI weights', async () => {
  assert.ok(key, 'a key must exist');
  const res = await call('/api/chat/completions', {
    method: 'POST',
    headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      messages: [{ role: 'user', content: 'What is a star?' }],
      max_tokens: 12,
    }),
  });
  assert.equal(res.status, 200);
  const body = await res.json();
  const content = body.choices[0].message.content;
  assert.equal(typeof content, 'string');
  assert.ok(content.length > 0, 'the model must emit text');
  assert.ok(body.usage.completion_tokens > 0);
  assert.ok(body.usage.prompt_tokens > 0);
  assert.equal(body.object, 'chat.completion');
  assert.ok(body.pari.inference_ms >= 0);
});

test('a key can read its own metadata', async () => {
  const res = await call('/api/keys', { headers: { Authorization: `Bearer ${key}` } });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.key.label, 'unit test');
  assert.ok(body.key.usage_total >= 1);
});

test('revoking a key makes it stop working', async () => {
  const revoke = await call('/api/keys/revoke', {
    method: 'POST',
    headers: { Authorization: `Bearer ${key}` },
  });
  assert.equal(revoke.status, 200);
  assert.equal((await revoke.json()).revoked, true);

  const after = await call('/api/chat/completions', {
    method: 'POST',
    headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt: 'Hello', max_tokens: 4 }),
  });
  assert.equal(after.status, 401);
});

test('unknown routes 404 with a JSON error', async () => {
  const res = await call('/api/nope');
  assert.equal(res.status, 404);
  const body = await res.json();
  assert.ok(body.error.message.includes('No route'));
});
