import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { copyFileSync, mkdirSync } from 'node:fs';

// Copy the onnxruntime-web WebAssembly runtime into public/ort so it is served from this
// site (GitHub Pages) rather than a CDN.
function copyOrt() {
  return {
    name: 'copy-ort',
    buildStart() {
      mkdirSync('public/ort', { recursive: true });
      for (const f of ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'])
        copyFileSync(`node_modules/onnxruntime-web/dist/${f}`, `public/ort/${f}`);
    },
  };
}

// base './' keeps asset paths relative, so the build works under /emotion-speaker-verification/
export default defineConfig({ base: './', plugins: [react(), copyOrt()] });
