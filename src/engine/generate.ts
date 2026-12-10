/**
 * Autoregressive generation with PARI's learned weights.
 *
 * Sampling: temperature, top-k, top-p and a repetition penalty, all applied to
 * the logits returned by the transformer. Tokens are produced one at a time,
 * decoded incrementally and streamed, and generation can be cancelled at any
 * point. The model sees the whole prompt in one batched prefill forward pass,
 * then decodes with its KV cache; when the context window fills, the cache is
 * rebuilt from the most recent tokens.
 */

import type { PariEngine } from './model';

export interface SamplingOptions {
  temperature: number;
  topK: number;
  topP: number;
  repetitionPenalty: number;
  maxTokens: number;
  /** End-of-sequence is suppressed until this many tokens have been produced. */
  minTokens?: number;
}

export const DEFAULT_SAMPLING: SamplingOptions = {
  temperature: 0.8,
  topK: 40,
  topP: 0.92,
  repetitionPenalty: 1.15,
  maxTokens: 120,
  minTokens: 0,
};

export type GenEvent =
  | { type: 'token'; id: number; text: string; index: number }
  | {
      type: 'done';
      reason: 'eos' | 'max_tokens' | 'cancelled' | 'context_limit';
      tokens: number;
      seconds: number;
      tokensPerSecond: number;
    };

function sampleFromLogits(
  logits: Float32Array,
  options: SamplingOptions,
  recent: readonly number[],
  banned?: number,
): number {
  const V = logits.length;
  const adjusted = new Float32Array(logits);
  if (banned !== undefined && banned >= 0 && banned < V) adjusted[banned] = -Infinity;

  if (options.repetitionPenalty > 1) {
    for (const id of new Set(recent)) {
      if (id < 0 || id >= V) continue;
      const v = adjusted[id];
      adjusted[id] = v > 0 ? v / options.repetitionPenalty : v * options.repetitionPenalty;
    }
  }

  const temperature = Math.max(options.temperature, 0.01);
  let max = -Infinity;
  for (let i = 0; i < V; i++) {
    adjusted[i] /= temperature;
    if (adjusted[i] > max) max = adjusted[i];
  }

  let sum = 0;
  for (let i = 0; i < V; i++) {
    adjusted[i] = Math.exp(adjusted[i] - max);
    sum += adjusted[i];
  }
  for (let i = 0; i < V; i++) adjusted[i] /= sum;

  // Rank all candidates once; use the ranking for both top-k and top-p.
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => adjusted[b] - adjusted[a]);
  const k = options.topK > 0 ? Math.min(options.topK, V) : V;
  let kept = order.slice(0, k);

  if (options.topP > 0 && options.topP < 1) {
    const nucleus: number[] = [];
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

export interface GenerateRequest {
  promptIds: number[];
  sampling: SamplingOptions;
  signal?: AbortSignal;
  onPromptPrimed?: (promptTokens: number) => void;
}

/** Stream tokens from the model until EOS, the token budget or cancellation. */
export async function* generate(
  engine: PariEngine,
  request: GenerateRequest,
): AsyncGenerator<GenEvent> {
  const { promptIds, sampling, signal } = request;
  const tokenizer = engine.tokenizer;
  const ctx = engine.contextWindow;

  let ids = promptIds.slice();
  if (!ids.length) ids = [tokenizer.bosId];
  if (ids.length > ctx - 8) ids = ids.slice(ids.length - (ctx - 8));

  engine.resetCache();
  request.onPromptPrimed?.(ids.length);

  let logits = await engine.forward(ids, 0);
  const decoder = new TextDecoder('utf-8', { fatal: false });
  const history: number[] = ids.slice(-96);
  const started = performance.now();
  let produced = 0;
  let reason: 'eos' | 'max_tokens' | 'cancelled' | 'context_limit' = 'max_tokens';

  for (let i = 0; i < sampling.maxTokens; i++) {
    if (signal?.aborted) {
      reason = 'cancelled';
      break;
    }

    const id = sampleFromLogits(
      logits,
      sampling,
      history,
      i < (sampling.minTokens ?? 0) ? tokenizer.eosId : undefined,
    );
    if (id === tokenizer.eosId) {
      reason = 'eos';
      break;
    }

    history.push(id);
    produced += 1;
    const bytes = tokenizer.tokenBytes(id);
    yield { type: 'token', id, text: bytes.length ? decoder.decode(bytes, { stream: true }) : '', index: produced - 1 };

    if (produced >= sampling.maxTokens) break;

    if (engine.positionsUsed >= ctx - 1) {
      // Context window is full: rebuild the KV cache from the recent tail.
      const tail = history.slice(-(ctx - 32));
      engine.resetCache();
      logits = await engine.forward(tail, 0);
      reason = 'context_limit';
    } else {
      logits = await engine.forward([id], engine.positionsUsed);
    }
  }

  const seconds = (performance.now() - started) / 1000;
  yield {
    type: 'done',
    reason,
    tokens: produced,
    seconds,
    tokensPerSecond: seconds > 0 ? produced / seconds : 0,
  };
}
