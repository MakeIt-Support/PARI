/**
 * Artifact tests: the shipped weights, tokenizer and model card must agree with
 * each other and with the architecture they claim to implement. This catches
 * the "pretend model" failure mode — e.g. a card describing weights that are
 * not the ones being served.
 */

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, '..');
const weightsDir = join(root, 'public', 'weights');

const card = JSON.parse(readFileSync(join(weightsDir, 'model-card.json'), 'utf8'));
const tokenizer = JSON.parse(readFileSync(join(weightsDir, 'tokenizer.json'), 'utf8'));
const catalog = JSON.parse(readFileSync(join(weightsDir, 'models.json'), 'utf8'));

test('catalog points at files that exist', () => {
  assert.ok(catalog.models.length >= 1);
  for (const model of catalog.models) {
    assert.ok(existsSync(join(weightsDir, model.card)), `${model.card} missing`);
    assert.ok(existsSync(join(weightsDir, model.weights)), `${model.weights} missing`);
    assert.ok(existsSync(join(weightsDir, model.tokenizer)), `${model.tokenizer} missing`);
  }
});

test('ONNX weights match the model card hash and size', () => {
  const path = join(weightsDir, card.weights_file);
  const bytes = readFileSync(path);
  assert.equal(bytes.length, card.weights_bytes, 'weights_bytes does not match the file');
  assert.equal(
    createHash('sha256').update(bytes).digest('hex'),
    card.weights_sha256,
    'SHA-256 does not match the model card',
  );
  assert.ok(statSync(path).size > 1_000_000, 'weights are suspiciously small');
});

test('declared parameter count matches the architecture', () => {
  const c = card.config;
  const headDim = c.d_model / c.n_heads;
  assert.equal(headDim, Math.floor(headDim), 'd_model must divide n_heads');
  const attn = c.d_model * 3 * c.d_model + c.d_model * c.d_model;
  const mlp = c.d_model * c.d_ff + c.d_ff * c.d_model;
  const norms = 2 * c.d_model * 2;
  const embedding = c.vocab_size * c.d_model;
  const finalNorm = c.d_model * 2;
  const expected = embedding + c.n_layers * (attn + mlp + norms) + finalNorm;
  // Embeddings and the LM head are tied, so they are counted once.
  assert.equal(card.parameters, expected, 'model card parameter count is not derivable from its config');
  assert.equal(card.vocab_size, c.vocab_size);
});

test('tokenizer and model vocabulary agree', () => {
  assert.equal(tokenizer.vocab_size, card.vocab_size);
  assert.equal(Object.keys(tokenizer.vocab).length, card.vocab_size);
  assert.ok(tokenizer.merges.length > 1000, 'expected a real learned merge table');
  assert.ok(tokenizer.merges.every((m) => typeof m === 'string' && m.includes(' ')));
});

test('training metrics are present and self-consistent', () => {
  const t = card.training;
  assert.equal(t.status, 'trained');
  assert.ok(t.tokens_seen > 100_000, 'a real training run should report tokens processed');
  assert.ok(t.steps > 0);
  assert.ok(t.val_loss !== null && t.val_loss > 0);
  assert.ok(Math.abs(Math.exp(t.val_loss) - t.val_perplexity) < 1, 'perplexity must equal exp(val_loss)');
  assert.equal(t.init.includes('random'), true, 'training must start from random init');
  assert.ok(Array.isArray(t.history) && t.history.length > 0, 'validation history missing');
});

test('model card keeps honesty notes and a context window', () => {
  assert.ok(card.context_window >= 64);
  assert.ok(Array.isArray(card.honesty) && card.honesty.length > 0);
  assert.ok(card.architecture.toLowerCase().includes('transformer'));
});
