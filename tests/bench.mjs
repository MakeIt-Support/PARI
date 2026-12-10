#!/usr/bin/env node
/**
 * Micro-benchmarks for the parts of PARI that run in JavaScript.
 *
 * Model inference speed is measured in the browser (the dashboard shows the
 * real tokens/second of the last generation); this script measures tokenizer
 * and retrieval throughput, which are pure JS and reproducible in Node.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { PariTokenizer } from '../src/engine/tokenizer.ts';
import { KnowledgeBase } from '../src/knowledge/index.ts';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const tokenizer = PariTokenizer.fromJSON(
  JSON.parse(readFileSync(join(root, 'public/weights/tokenizer.json'), 'utf8')),
);

const text = `PARI is a decoder-only Transformer language model. It was trained from
random initialisation on a small corpus of licensed text, tokenised with its own
byte-level BPE vocabulary, and exported to ONNX so that inference can run on the
visitor's device. This paragraph is used to measure tokenizer throughput. `.repeat(40);

const encodeRuns = 40;
let t0 = performance.now();
let tokenCount = 0;
for (let i = 0; i < encodeRuns; i++) tokenCount += tokenizer.encode(text).length;
const encodeMs = performance.now() - t0;

const ids = tokenizer.encode(text);
t0 = performance.now();
for (let i = 0; i < encodeRuns; i++) tokenizer.decode(ids);
const decodeMs = performance.now() - t0;

const manifest = JSON.parse(readFileSync(join(root, 'public/knowledge/manifest.json'), 'utf8'));
const kb = new KnowledgeBase();
const docs = [];
for (const shard of manifest.shards) {
  docs.push(...JSON.parse(readFileSync(join(root, 'public/knowledge', shard), 'utf8')).docs);
}
t0 = performance.now();
kb.setDocuments(docs);
const indexMs = performance.now() - t0;

const queries = ['photosynthesis', 'why is the sky blue', 'who invented the telephone', 'what is a volcano'];
t0 = performance.now();
let hits = 0;
for (let i = 0; i < 50; i++) hits += kb.search(queries[i % queries.length], 3).length;
const searchMs = performance.now() - t0;

console.log('PARI JavaScript benchmarks (measured on this machine)');
console.log(`  corpus text                ${text.length.toLocaleString()} chars`);
console.log(`  tokenizer encode           ${(encodeMs / encodeRuns).toFixed(2)} ms/run · ${Math.round(tokenCount / (encodeMs / 1000)).toLocaleString()} tokens/s`);
console.log(`  tokenizer decode           ${(decodeMs / encodeRuns).toFixed(2)} ms/run · ${ids.length} tokens`);
console.log(`  knowledge index build      ${indexMs.toFixed(0)} ms for ${docs.length.toLocaleString()} passages`);
console.log(`  retrieval (50 queries)     ${(searchMs / 50).toFixed(2)} ms/query · ${hits} hits`);
