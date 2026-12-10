import { createReadStream, statSync } from 'node:fs';
import { join } from 'node:path';
import { defineConfig, type Plugin } from 'vite';

/**
 * ONNX Runtime dynamically imports its wasm loader from the configured
 * `wasmPaths` directory. During `vite dev`, files under public/ cannot be
 * imported through the transform pipeline, so serve /ort/* directly. In a
 * production build these are ordinary static files and no middleware runs.
 */
function serveOrtRuntime(): Plugin {
  return {
    name: 'pari-serve-ort-runtime',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const path = (req.url ?? '').split('?')[0];
        if (!path.startsWith('/ort/')) return next();
        const file = join(process.cwd(), 'public', decodeURIComponent(path));
        try {
          const stat = statSync(file);
          res.setHeader('Content-Type', path.endsWith('.wasm') ? 'application/wasm' : 'text/javascript');
          res.setHeader('Content-Length', stat.size);
          res.setHeader('Cache-Control', 'no-cache');
          createReadStream(file).pipe(res);
        } catch {
          next();
        }
      });
    },
  };
}

// PARI is a plain static site. No backend, no server middleware beyond the dev
// helper above: production serves the app, the ONNX weights and the knowledge
// shards as static assets.
export default defineConfig({
  plugins: [serveOrtRuntime()],
  resolve: {
    // Use ONNX Runtime's "external wasm" build so the runtime files are served
    // once from /ort (public/) instead of being bundled twice into dist/assets.
    conditions: ['onnxruntime-web-use-extern-wasm', 'import', 'module', 'browser', 'default'],
  },
  build: {
    target: 'es2022',
    // Keep wasm/onnx assets as real files; they must be fetched, not inlined.
    assetsInlineLimit: 0,
  },
  server: {
    host: '0.0.0.0',
    port: 3000,
    strictPort: false,
    // Only the exact preview hostname supplied for this VM is allowed, via env.
    allowedHosts: (process.env.__VITE_ADDITIONAL_SERVER_ALLOWED_HOSTS ?? '')
      .split(',')
      .map((h) => h.trim())
      .filter(Boolean),
  },
  preview: {
    host: '0.0.0.0',
    port: 3000,
    strictPort: false,
    allowedHosts: (process.env.__VITE_ADDITIONAL_SERVER_ALLOWED_HOSTS ?? '')
      .split(',')
      .map((h) => h.trim())
      .filter(Boolean),
  },
});
