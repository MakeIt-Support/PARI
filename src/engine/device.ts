/**
 * Device capability detection.
 *
 * PARI prefers WebGPU and falls back to ONNX Runtime's WASM (SIMD) backend.
 * Nothing here is guessed for display: `detectDevice()` reports what the
 * browser actually answered.
 */

// Minimal structural WebGPU types: the app targets browsers with and without
// WebGPU, so it does not depend on a particular lib.dom version.
interface GpuAdapterInfoLike {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

interface GpuAdapterLike {
  info?: GpuAdapterInfoLike;
}

interface GpuLike {
  requestAdapter(): Promise<GpuAdapterLike | null>;
}

export interface DeviceCaps {
  webgpu: boolean;
  webgpuAdapter: string | null;
  wasm: boolean;
  simd: boolean;
  threads: number;
  crossOriginIsolated: boolean;
  hardwareConcurrency: number;
  deviceMemoryGB: number | null;
  mobile: boolean;
  checkedAt: number;
}

let cached: DeviceCaps | null = null;

function wasmSimdSupported(): boolean {
  try {
    // Minimal v128 test module produced by wat2wasm inlined as bytes.
    const bytes = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
      0x00, 0x01, 0x7b, 0x03, 0x02, 0x01, 0x00, 0x0a, 0x0a, 0x01, 0x08, 0x00,
      0xfd, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b,
    ]);
    return WebAssembly.validate(bytes);
  } catch {
    return false;
  }
}

export async function detectDevice(force = false): Promise<DeviceCaps> {
  if (cached && !force) return cached;

  let webgpu = false;
  let adapterName: string | null = null;
  const nav = navigator as Navigator & { gpu?: GpuLike };
  if (nav.gpu) {
    try {
      // A browser with a busy GPU can leave requestAdapter pending. Waiting is
      // better than starting the app without a device, but not forever: after
      // three seconds the WASM backend is used instead.
      const adapter = await Promise.race([
        nav.gpu.requestAdapter(),
        new Promise<null>((resolve) => window.setTimeout(() => resolve(null), 3000)),
      ]);
      if (adapter) {
        webgpu = true;
        const info = adapter.info;
        adapterName = info
          ? [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'available'
          : 'available';
      }
    } catch {
      webgpu = false;
    }
  }

  const mobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  const mem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;

  cached = {
    webgpu,
    webgpuAdapter: adapterName,
    wasm: typeof WebAssembly === 'object',
    simd: wasmSimdSupported(),
    threads: navigator.hardwareConcurrency || 1,
    crossOriginIsolated: typeof crossOriginIsolated !== 'undefined' ? crossOriginIsolated : false,
    hardwareConcurrency: navigator.hardwareConcurrency || 1,
    deviceMemoryGB: typeof mem === 'number' ? mem : null,
    mobile,
    checkedAt: Date.now(),
  };
  return cached;
}

export function executionLabel(caps: DeviceCaps, backend: 'webgpu' | 'wasm' | null): string {
  if (backend === 'webgpu') return 'WebGPU (GPU)';
  if (backend === 'wasm') return `WebAssembly SIMD (CPU${caps.threads > 1 && caps.crossOriginIsolated ? ', multi-thread' : ', single thread'})`;
  return 'not loaded';
}
