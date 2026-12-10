#!/usr/bin/env node
// Copies the ONNX Runtime Web runtime files into public/ort so the app serves
// its own inference runtime from its own origin (no CDN, no third-party calls).
//
// ONNX Runtime 1.31's `onnxruntime-web/webgpu` (external-wasm) entry loads the
// asyncify build, which contains both the WebGPU and CPU (WASM SIMD) execution
// providers — so it covers the WebGPU path and the CPU fallback with one binary.
import { copyFileSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const src = join(root, 'node_modules', 'onnxruntime-web', 'dist');
const dst = join(root, 'public', 'ort');

if (!existsSync(src)) {
  console.error('[copy-ort] onnxruntime-web is not installed. Run `npm install` first.');
  process.exit(1);
}
mkdirSync(dst, { recursive: true });

const wanted = readdirSync(src).filter((f) => /^ort-wasm-simd-threaded\.asyncify\.(wasm|mjs)$/.test(f));
let copied = 0;
for (const file of wanted) {
  copyFileSync(join(src, file), join(dst, file));
  copied += 1;
}
if (copied < 2) {
  console.error('[copy-ort] expected the wasm runtime files in', src);
  process.exit(1);
}
console.log(`[copy-ort] ${copied} runtime files -> public/ort`);

// The API function runs the same runtime on the plain WASM build in Node. Ship
// those two files next to the function so its wasm path is not guesswork in a
// bundled deployment.
const fnDst = join(root, 'netlify', 'functions', 'lib', 'ort');
mkdirSync(fnDst, { recursive: true });
const nodeWanted = readdirSync(src).filter((f) => /^ort-wasm-simd-threaded\.(wasm|mjs)$/.test(f));
for (const file of nodeWanted) copyFileSync(join(src, file), join(fnDst, file));
if (nodeWanted.length < 2) {
  console.error('[copy-ort] expected the node wasm runtime files in', src);
  process.exit(1);
}
console.log(`[copy-ort] ${nodeWanted.length} function runtime files -> netlify/functions/lib/ort`);
