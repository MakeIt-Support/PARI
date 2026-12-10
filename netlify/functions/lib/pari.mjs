/**
 * PARI server-side inference for the hosted API.
 *
 * This module runs the same exported ONNX graph the browser uses, on
 * ONNX Runtime's WebAssembly backend inside a Netlify Function. Every token is
 * computed from PARI's trained weights; there is no external model API, no
 * canned reply and no fallback text. If the weights cannot be loaded the module
 * throws and the API returns 503 instead of inventing an answer.
 *
 * The tokenizer below is a line-for-line port of src/engine/tokenizer.ts and the
 * decoding loop mirrors src/engine/generate.ts, so the API and the browser
 * produce the same distribution from the same prompt.
 */

import { existsSync, readdirSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..', '..', '..');

/* ------------------------------------------------------------------ files */

/**
 * Netlify packs `included_files` into the function bundle, Lambda unpacks it at
 * a task root, and `netlify dev` runs from the repository. Probe the plausible
 * roots rather than assuming one layout.
 */
function candidates(...parts) {
  const roots = [
    process.env.PARI_ROOT,
    ROOT,
    process.cwd(),
    process.env.LAMBDA_TASK_ROOT,
    '/var/task',
  ].filter(Boolean);
  const out = [];
  for (const root of roots) out.push(join(root, ...parts));
  return out;
}

export function findFile(...parts) {
  if (process.env.PARI_WEIGHTS_DIR && parts[0] === 'public' && parts[1] === 'weights') {
    const hit = candidates('public', 'weights', ...parts.slice(2)).concat(
      join(process.env.PARI_WEIGHTS_DIR, ...parts.slice(2)),
    );
    for (const p of hit) if (existsSync(p)) return p;
  }
  for (const p of candidates(...parts)) if (existsSync(p)) return p;
  return null;
}

/* -------------------------------------------------------------- tokenizer */

function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i += 1) bs.push(i);
  for (let i = 161; i <= 172; i += 1) bs.push(i);
  for (let i = 174; i <= 255; i += 1) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b += 1) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n += 1;
    }
  }
  const byteToChar = new Array(256);
  const charToByte = new Map();
  for (let i = 0; i < bs.length; i += 1) {
    const ch = String.fromCharCode(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const PATTERN =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const SPECIAL = new Set(['<pad>', '<unk>', '<bos>', '<eos>']);

export class Tokenizer {
  constructor(json) {
    this.vocab = new Map(Object.entries(json.vocab));
    this.inverse = new Map([...this.vocab].map(([k, v]) => [v, k]));
    this.ranks = new Map();
    json.merges.forEach((merge, i) => this.ranks.set(merge, i));
    this.padId = json.special_tokens.pad;
    this.unkId = json.special_tokens.unk;
    this.bosId = json.special_tokens.bos;
    this.eosId = json.special_tokens.eos;
    this.vocabSize = this.vocab.size;
    const table = bytesToUnicode();
    this.byteToChar = table.byteToChar;
    this.charToByte = table.charToByte;
    this.encoder = new TextEncoder();
    this.decoder = new TextDecoder('utf-8', { fatal: false });
    this.cache = new Map();
  }

  encode(text) {
    if (!text) return [];
    const out = [];
    for (const piece of text.match(PATTERN) ?? []) out.push(...this.encodePiece(piece));
    return out;
  }

  encodePiece(piece) {
    const hit = this.cache.get(piece);
    if (hit) return hit;
    const bytes = this.encoder.encode(piece);
    let symbols = Array.from(bytes, (b) => this.byteToChar[b]);
    while (symbols.length > 1) {
      let bestRank = Infinity;
      let bestIndex = -1;
      for (let i = 0; i < symbols.length - 1; i += 1) {
        const rank = this.ranks.get(`${symbols[i]} ${symbols[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIndex = i;
        }
      }
      if (bestIndex < 0) break;
      const merged = [];
      for (let i = 0; i < symbols.length; i += 1) {
        if (i === bestIndex && i + 1 < symbols.length) {
          merged.push(symbols[i] + symbols[i + 1]);
          i += 1;
        } else {
          merged.push(symbols[i]);
        }
      }
      symbols = merged;
    }
    const ids = [];
    for (const symbol of symbols) {
      const id = this.vocab.get(symbol);
      if (id === undefined) for (const ch of symbol) ids.push(this.vocab.get(ch) ?? this.unkId);
      else ids.push(id);
    }
    if (this.cache.size < 50_000) this.cache.set(piece, ids);
    return ids;
  }

  decode(ids) {
    const bytes = [];
    for (const id of ids) {
      const token = this.inverse.get(id);
      if (token === undefined || SPECIAL.has(token)) continue;
      for (const ch of token) {
        const b = this.charToByte.get(ch);
        if (b === undefined) bytes.push(...this.encoder.encode(ch));
        else bytes.push(b);
      }
    }
    return this.decoder.decode(new Uint8Array(bytes));
  }
}

/* ------------------------------------------------------------------ engine */

let bootPromise = null;

/** Load weights + tokenizer + ONNX session once per warm function instance. */
export function boot() {
  if (!bootPromise) {
    bootPromise = (async () => {
      const cardPath = findFile('public', 'weights', 'model-card.json');
      const tokPath = findFile('public', 'weights', 'tokenizer.json');
      // The catalog names the active weights file, so a new export does not
      // need a code change here or an environment variable on the host.
      let activeWeights = process.env.PARI_WEIGHTS ?? null;
      if (!activeWeights) {
        const catalogPath = findFile('public', 'weights', 'models.json');
        if (catalogPath) {
          try {
            const catalog = JSON.parse(await readFile(catalogPath, 'utf8'));
            activeWeights = catalog?.models?.[0]?.weights ?? null;
          } catch {
            activeWeights = null;
          }
        }
      }
      const onnxPath = process.env.PARI_WEIGHTS_PATH
        ? findFile(process.env.PARI_WEIGHTS_PATH) ?? process.env.PARI_WEIGHTS_PATH
        : findFile('public', 'weights', activeWeights ?? 'pari-base-v3.onnx');
      if (!cardPath || !tokPath || !onnxPath || !existsSync(onnxPath)) {
        throw new Error(
          `PARI weights are not available in this deployment (card=${Boolean(cardPath)}, tokenizer=${Boolean(
            tokPath,
          )}, onnx=${Boolean(onnxPath)}).`,
        );
      }

      const [card, tokenizerJson, ort] = await Promise.all([
        readFile(cardPath, 'utf8').then(JSON.parse),
        readFile(tokPath, 'utf8').then(JSON.parse),
        import('onnxruntime-web'),
      ]);

      ort.env.wasm.numThreads = 1;
      ort.env.logLevel = 'error';
      // A bundled function cannot rely on the runtime locating its own wasm, so
      // ship the exact files with the function (scripts/copy-ort.mjs) and point
      // the runtime at whichever layout this deployment ended up with.
      const wasmDir = [
        join(HERE, 'ort'),
        join(ROOT, 'netlify', 'functions', 'lib', 'ort'),
        join(process.env.LAMBDA_TASK_ROOT ?? '', 'ort'),
        '/var/task/ort',
        '/var/task/netlify/functions/lib/ort',
      ].find((dir) => {
        try {
          return existsSync(dir) && readdirSync(dir).some((f) => f === 'ort-wasm-simd-threaded.wasm');
        } catch {
          return false;
        }
      });
      if (wasmDir) ort.env.wasm.wasmPaths = `${wasmDir}/`;

      const bytes = await readFile(onnxPath);
      const t0 = Date.now();
      const session = await ort.InferenceSession.create(new Uint8Array(bytes), {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      return {
        ort,
        session,
        card,
        tokenizer: new Tokenizer(tokenizerJson),
        onnxPath,
        loadMs: Date.now() - t0,
      };
    })().catch((error) => {
      bootPromise = null;
      throw error;
    });
  }
  return bootPromise;
}

/* ---------------------------------------------------------------- sampling */

function sampleFromLogits(ort, logits, options, recent) {
  const V = logits.length;
  const adjusted = new Float32Array(logits);

  if (options.repetitionPenalty > 1) {
    for (const id of new Set(recent)) {
      if (id < 0 || id >= V) continue;
      const v = adjusted[id];
      adjusted[id] = v > 0 ? v / options.repetitionPenalty : v * options.repetitionPenalty;
    }
  }

  const temperature = Math.max(options.temperature, 0.01);
  let max = -Infinity;
  for (let i = 0; i < V; i += 1) {
    adjusted[i] /= temperature;
    if (adjusted[i] > max) max = adjusted[i];
  }
  let sum = 0;
  for (let i = 0; i < V; i += 1) {
    adjusted[i] = Math.exp(adjusted[i] - max);
    sum += adjusted[i];
  }
  for (let i = 0; i < V; i += 1) adjusted[i] /= sum;

  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => adjusted[b] - adjusted[a]);
  const k = options.topK > 0 ? Math.min(options.topK, V) : V;
  let kept = order.slice(0, k);
  if (options.topP > 0 && options.topP < 1) {
    const nucleus = [];
    let cumulative = 0;
    for (const id of kept) {
      nucleus.push(id);
      cumulative += adjusted[id];
      if (cumulative >= options.topP) break;
    }
    kept = nucleus;
  }
  let total = 0;
  for (const id of kept) total += adjusted[id];
  if (total <= 0) return kept[0] ?? 0;
  let r = Math.random() * total;
  for (const id of kept) {
    r -= adjusted[id];
    if (r <= 0) return id;
  }
  return kept[kept.length - 1];
}

/**
 * One generation pass. Prefill the prompt in a single forward, then decode one
 * token at a time against the KV cache, exactly like the browser engine.
 */
export async function generate({
  prompt,
  maxTokens = 160,
  temperature = 0.8,
  topK = 40,
  topP = 0.92,
  repetitionPenalty = 1.15,
}) {
  const { ort, session, card, tokenizer } = await boot();
  const ctx = card.context_window;
  const { n_layers, n_heads, d_model } = card.config;
  const headDim = d_model / n_heads;
  const vocab = card.vocab_size;

  const promptIds = [tokenizer.bosId, ...tokenizer.encode(prompt)];
  let ids = promptIds;
  if (ids.length > ctx - 8) ids = ids.slice(ids.length - (ctx - 8));

  const cacheShape = [n_layers, 1, n_heads, 1, headDim];
  const cacheSize = cacheShape.reduce((a, b) => a * b, 1);
  let pastK = new ort.Tensor('float32', new Float32Array(cacheSize), cacheShape);
  let pastV = new ort.Tensor('float32', new Float32Array(cacheSize), cacheShape);
  let cacheLength = 1;
  let positions = 0;

  const forward = async (batch, posStart) => {
    const T = batch.length;
    const P = cacheLength;
    const total = P + T;
    const mask = new Float32Array(T * total).fill(-Infinity);
    for (let q = 0; q < T; q += 1) {
      for (let k = 1; k < P + q + 1; k += 1) mask[q * total + k] = 0;
    }
    const results = await session.run({
      input_ids: new ort.Tensor('int64', BigInt64Array.from(batch, (x) => BigInt(x)), [1, T]),
      past_k: pastK,
      past_v: pastV,
      pos_start: new ort.Tensor('int64', BigInt64Array.from([BigInt(posStart)]), []),
      attn_mask: new ort.Tensor('float32', mask, [1, 1, T, total]),
    });
    pastK = results.present_k;
    pastV = results.present_v;
    cacheLength = total;
    positions = posStart + T;
    const data = results.logits.data;
    return data.subarray(data.length - vocab);
  };

  const started = Date.now();
  let logits = await forward(ids, 0);
  const recent = ids.slice(-96);
  const produced = [];
  let reason = 'max_tokens';

  for (let i = 0; i < maxTokens; i += 1) {
    const id = sampleFromLogits(ort, logits, { temperature, topK, topP, repetitionPenalty }, recent);
    if (id === tokenizer.eosId) {
      reason = 'eos';
      break;
    }
    recent.push(id);
    produced.push(id);
    if (positions >= ctx - 1) {
      reason = 'context_limit';
      break;
    }
    logits = await forward([id], positions);
  }

  const ms = Date.now() - started;
  return {
    text: tokenizer.decode(produced).trim(),
    prompt_tokens: promptIds.length,
    completion_tokens: produced.length,
    finish_reason: reason,
    inference_ms: ms,
    tokens_per_second: ms > 0 ? Number(((produced.length / ms) * 1000).toFixed(1)) : 0,
    model: `${card.name}-${card.version}`,
  };
}

/** Prompt shapes that match the corpus formats PARI was trained on. */
export function buildPrompt({ messages, prompt, mode }) {
  const history = Array.isArray(messages) ? messages : [];
  const last = prompt ?? [...history].reverse().find((m) => m.role === 'user')?.content ?? '';
  const question = String(last).trim().slice(0, 2000);
  const creative = /^(write|compose|continue|finish|tell me a story|make up|imagine)\b/i.test(question);
  const effectiveMode = mode ?? (creative ? 'continuation' : 'chat');
  if (effectiveMode === 'continuation') return { text: question, mode: effectiveMode };

  // The v3 corpus is mostly the Alpaca shape, so the API uses the same literal
  // wording: "### Instruction:" then "### Response:".
  const prior = history.slice(0, Math.max(0, history.length - 1)).slice(-3);
  const earlier = prior
    .map((m) =>
      m.role === 'user'
        ? `### Instruction:\n${String(m.content).trim().split(/\s+/).slice(0, 60).join(' ')}`
        : `### Response:\n${String(m.content).trim().split(/\s+/).slice(0, 80).join(' ')}`,
    )
    .join('\n\n');
  const text = `${earlier ? `${earlier}\n\n` : ''}### Instruction:\n${question}\n### Response:\n`;
  return { text, mode: effectiveMode };
}
