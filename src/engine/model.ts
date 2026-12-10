/**
 * PARI inference engine.
 *
 * Loads the trained ONNX weights into ONNX Runtime Web, keeps a KV cache and
 * performs real forward passes of PARI's transformer on the user's device.
 * There is no network inference call anywhere in this file: after the weights
 * are downloaded (once, cached in IndexedDB) every token is computed locally by
 * WebGPU or WASM.
 */

import * as ort from 'onnxruntime-web/webgpu';
import { PariTokenizer, type TokenizerJSON } from './tokenizer';
import { idbGet, idbPut } from './cache';
import type { DeviceCaps } from './device';

const BASE = import.meta.env.BASE_URL;

export interface ModelInfo {
  id: string;
  label: string;
  card: string;
  weights: string;
  tokenizer: string;
}

export interface ModelCard {
  name: string;
  id: string;
  version: string;
  architecture: string;
  weights_file: string;
  weights_bytes: number;
  weights_sha256: string;
  parameters: number;
  vocab_size: number;
  context_window: number;
  config: {
    vocab_size: number;
    d_model: number;
    n_layers: number;
    n_heads: number;
    d_ff: number;
    max_seq_len: number;
    rope_theta: number;
  };
  training: {
    status: string;
    steps: number;
    max_steps: number | null;
    tokens_seen: number;
    train_loss: number | null;
    val_loss: number | null;
    val_perplexity: number | null;
    optimizer: string;
    learning_rate: number;
    batch_size: number;
    context: number;
    hardware: string;
    init: string;
    completed_at: string | null;
    history: { step: number; train_loss: number; val_loss: number }[];
    data?: {
      train_tokens?: number;
      val_tokens?: number;
      sources?: { id: string; license: string; domain?: string; docs: number; status: string }[];
    };
  };
  honesty: string[];
  exported_at: string;
  evaluation?: Record<string, unknown>;
}

export interface LoadProgress {
  phase: 'catalog' | 'tokenizer' | 'weights' | 'session';
  loaded: number;
  total: number;
  fromCache: boolean;
  message: string;
}

export type Backend = 'webgpu' | 'wasm';

export async function listModels(): Promise<ModelInfo[]> {
  const res = await fetch(`${BASE}weights/models.json`, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`Could not load the model catalog (HTTP ${res.status}).`);
  const data = (await res.json()) as { models: ModelInfo[] };
  if (!data.models?.length) throw new Error('The model catalog is empty.');
  return data.models;
}

export async function fetchModelCard(info: ModelInfo): Promise<ModelCard> {
  const res = await fetch(`${BASE}weights/${info.card}`, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`Could not load the model card (HTTP ${res.status}).`);
  return (await res.json()) as ModelCard;
}

async function downloadWithProgress(
  url: string,
  onProgress: (loaded: number, total: number) => void,
): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed (HTTP ${res.status}) for ${url}`);
  const total = Number(res.headers.get('content-length') ?? 0);
  if (!res.body) return await res.arrayBuffer();

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress(loaded, total);
    }
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out.buffer;
}

function configureRuntime(caps: DeviceCaps, backend: Backend): void {
  ort.env.wasm.wasmPaths = `${BASE}ort/`;
  ort.env.wasm.simd = caps.simd;
  // Threads need SharedArrayBuffer, which needs cross-origin isolation.
  ort.env.wasm.numThreads = caps.crossOriginIsolated ? Math.min(4, caps.hardwareConcurrency) : 1;
  ort.env.logLevel = 'error';
  if (backend === 'webgpu') {
    ort.env.webgpu.powerPreference = 'high-performance';
  }
}

export interface LoadOptions {
  caps: DeviceCaps;
  onProgress?: (progress: LoadProgress) => void;
  signal?: AbortSignal;
}

export class PariEngine {
  readonly card: ModelCard;
  readonly tokenizer: PariTokenizer;
  readonly backend: Backend;
  readonly loadSeconds: number;
  readonly weightsFromCache: boolean;

  private session: ort.InferenceSession;
  private pastK: ort.Tensor | null = null;
  private pastV: ort.Tensor | null = null;
  private cacheLength = 0; // includes the masked dummy slot at index 0
  private realPositions = 0; // tokens actually conditioned on
  private disposed = false;

  private constructor(args: {
    card: ModelCard;
    tokenizer: PariTokenizer;
    session: ort.InferenceSession;
    backend: Backend;
    loadSeconds: number;
    weightsFromCache: boolean;
  }) {
    this.card = args.card;
    this.tokenizer = args.tokenizer;
    this.session = args.session;
    this.backend = args.backend;
    this.loadSeconds = args.loadSeconds;
    this.weightsFromCache = args.weightsFromCache;
  }

  static async load(info: ModelInfo, options: LoadOptions): Promise<PariEngine> {
    const { caps, onProgress, signal } = options;
    const started = performance.now();
    const report = (p: LoadProgress) => onProgress?.(p);
    const guard = () => {
      if (signal?.aborted) throw new DOMException('Load cancelled', 'AbortError');
    };

    report({ phase: 'catalog', loaded: 0, total: 1, fromCache: true, message: 'Reading model card' });
    const card = await fetchModelCard(info);
    guard();

    // Tokenizer
    const tokKey = `tokenizer:${info.id}`;
    // Storage can be locked or full. A failed read means "not cached", not
    // "cannot load": the tokenizer is fetched from the same origin instead.
    let tokJson: TokenizerJSON | null = null;
    try {
      tokJson = (await idbGet<TokenizerJSON>('tokenizer', tokKey)) ?? null;
    } catch {
      tokJson = null;
    }
    let tokenizerFromCache = true;
    if (!tokJson) {
      tokenizerFromCache = false;
      const res = await fetch(`${BASE}weights/${info.tokenizer}`);
      if (!res.ok) throw new Error(`Could not load the tokenizer (HTTP ${res.status}).`);
      tokJson = (await res.json()) as TokenizerJSON;
      try {
        await idbPut('tokenizer', tokKey, tokJson);
      } catch {
        // Session-only storage; the tokenizer is already in memory.
      }
    }
    const tokenizer = PariTokenizer.fromJSON(tokJson);
    guard();

    // Weights: IndexedDB first, then network with progress.
    const weightsKey = `weights:${card.id}:${card.weights_sha256.slice(0, 16)}`;
    let bytes: ArrayBuffer | undefined;
    try {
      bytes = await idbGet<ArrayBuffer>('weights', weightsKey);
    } catch {
      bytes = undefined;
    }
    let fromCache = Boolean(bytes);
    if (!bytes) {
      report({
        phase: 'weights',
        loaded: 0,
        total: card.weights_bytes,
        fromCache: false,
        message: `Downloading ${(card.weights_bytes / 1e6).toFixed(1)} MB of PARI weights`,
      });
      bytes = await downloadWithProgress(`${BASE}weights/${info.weights}`, (loaded, total) => {
        report({
          phase: 'weights',
          loaded,
          total: total || card.weights_bytes,
          fromCache: false,
          message: `Downloading PARI weights ${(loaded / 1e6).toFixed(1)} / ${((total || card.weights_bytes) / 1e6).toFixed(1)} MB`,
        });
      });
      guard();
      try {
        await idbPut('weights', weightsKey, bytes);
      } catch {
        // Storage may be full; inference still works for this session.
      }
    } else {
      report({
        phase: 'weights',
        loaded: bytes.byteLength,
        total: bytes.byteLength,
        fromCache: true,
        message: 'PARI weights loaded from browser storage',
      });
    }
    guard();

    // Session creation: WebGPU first, WASM fallback.
    const order: Backend[] = caps.webgpu ? ['webgpu', 'wasm'] : ['wasm'];
    let session: ort.InferenceSession | null = null;
    let backend: Backend = 'wasm';
    let lastError: unknown = null;
    for (const candidate of order) {
      try {
        report({ phase: 'session', loaded: 0, total: 1, fromCache, message: `Creating ${candidate.toUpperCase()} session` });
        configureRuntime(caps, candidate);
        const executionProviders =
          candidate === 'webgpu'
            ? [{ name: 'webgpu' as const, preferredLayout: 'NCHW' as const }]
            : (['wasm'] as const);
        session = await ort.InferenceSession.create(bytes, {
          executionProviders: executionProviders as unknown as string[],
          graphOptimizationLevel: 'all',
          enableCpuMemArena: false,
        });
        backend = candidate;
        break;
      } catch (error) {
        lastError = error;
        console.warn(`[pari] ${candidate} session failed, trying next backend`, error);
      }
    }
    if (!session) {
      throw new Error(
        `Could not create an inference session. WebGPU/WASM initialisation failed: ${
          lastError instanceof Error ? lastError.message : String(lastError)
        }`,
      );
    }

    if (backend !== 'webgpu' && caps.webgpu) {
      report({
        phase: 'session',
        loaded: 1,
        total: 1,
        fromCache,
        message: 'WebGPU unavailable for this model, running on WebAssembly',
      });
    }

    const engine = new PariEngine({
      card,
      tokenizer,
      session,
      backend,
      loadSeconds: (performance.now() - started) / 1000,
      weightsFromCache: fromCache && tokenizerFromCache,
    });
    engine.resetCache();
    return engine;
  }

  get contextWindow(): number {
    return this.card.context_window;
  }

  get positionsUsed(): number {
    return this.realPositions;
  }

  get cacheBytes(): number {
    if (!this.pastK || !this.pastV) return 0;
    const k = this.pastK.data as Float32Array;
    const v = this.pastV.data as Float32Array;
    return k.byteLength + v.byteLength;
  }

  resetCache(): void {
    const { n_layers, n_heads } = this.card.config;
    const headDim = this.card.config.d_model / n_heads;
    // One masked dummy slot keeps all cache tensors non-empty, which keeps the
    // dynamically-exported ONNX graph on its fast path and is trivially masked.
    const shape = [n_layers, 1, n_heads, 1, headDim];
    this.pastK = new ort.Tensor('float32', new Float32Array(shape.reduce((a, b) => a * b, 1)), shape);
    this.pastV = new ort.Tensor('float32', new Float32Array(shape.reduce((a, b) => a * b, 1)), shape);
    this.cacheLength = 1;
    this.realPositions = 0;
  }

  /**
   * Run one forward pass over `ids` (prefill when length > 1) and return the
   * logits of the final position.
   */
  async forward(ids: readonly number[], posStart: number): Promise<Float32Array> {
    if (this.disposed) throw new Error('The model was unloaded.');
    if (!ids.length) throw new Error('forward() needs at least one token id.');
    if (!this.pastK || !this.pastV) this.resetCache();
    const T = ids.length;
    const P = this.cacheLength;
    const total = P + T;

    const inputIds = BigInt64Array.from(ids, (x) => BigInt(x));
    const posStartTensor = BigInt64Array.from([BigInt(posStart)]);
    const mask = new Float32Array(T * total);
    mask.fill(-Infinity);
    for (let q = 0; q < T; q++) {
      // Query q may attend every cached position and current tokens up to q.
      for (let k = 1; k < P + q + 1; k++) mask[q * total + k] = 0;
      // Current-token columns start at P.
    }
    // Note: dim 0 of the cache is the masked dummy slot, so k starts at 1.

    const feeds: Record<string, ort.Tensor> = {
      input_ids: new ort.Tensor('int64', inputIds, [1, T]),
      past_k: this.pastK as ort.Tensor,
      past_v: this.pastV as ort.Tensor,
      pos_start: new ort.Tensor('int64', posStartTensor, []),
      attn_mask: new ort.Tensor('float32', mask, [1, 1, T, total]),
    };

    let results: ort.InferenceSession.OnnxValueMapType;
    try {
      results = await this.session.run(feeds);
    } catch (error) {
      this.resetCache();
      throw new Error(
        `Inference failed on the ${this.backend} backend: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
    }

    const logits = results.logits as ort.Tensor;
    this.pastK = results.present_k as ort.Tensor;
    this.pastV = results.present_v as ort.Tensor;
    this.cacheLength = total;
    this.realPositions = posStart + T;

    const data = logits.data as Float32Array;
    const vocab = this.card.vocab_size;
    return data.subarray(data.length - vocab);
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    this.pastK = null;
    this.pastV = null;
    try {
      await this.session.release?.();
    } catch {
      // ignore
    }
  }
}
