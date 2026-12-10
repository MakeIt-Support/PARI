import * as ort from 'onnxruntime-web';

ort.env.wasm.numThreads = 1;

const session = await ort.InferenceSession.create('public/weights/pari-tiny-v1.onnx', {
  executionProviders: ['wasm'],
});
console.log('inputs', session.inputNames, 'outputs', session.outputNames);

const ids = new BigInt64Array([1n, 5n, 9n, 12n]);
const L = 4, H = 4, Dh = 32, P = 1;
const cache = new Float32Array(L * 1 * H * P * Dh);
const T = 4;
const mask = new Float32Array(1 * 1 * T * (P + T)).fill(-Infinity);
for (let q = 0; q < T; q++) for (let d = 0; d <= q; d++) mask[q * (P + T) + 1 + d] = 0;

const t0 = performance.now();
const out = await session.run({
  input_ids: new ort.Tensor('int64', ids, [1, T]),
  past_k: new ort.Tensor('float32', cache, [L, 1, H, P, Dh]),
  past_v: new ort.Tensor('float32', cache, [L, 1, H, P, Dh]),
  pos_start: new ort.Tensor('int64', BigInt64Array.from([0n]), []),
  attn_mask: new ort.Tensor('float32', mask, [1, 1, T, P + T]),
});
console.log('run ms', (performance.now() - t0).toFixed(1));
console.log('logits dims', out.logits.dims);
const last = Array.from(out.logits.data.slice(-4096));
console.log('argmax', last.indexOf(Math.max(...last)));
