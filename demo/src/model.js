// Loads the ECAPA-TDNN ONNX model and turns audio into speaker embeddings, all in the browser.
import * as ort from 'onnxruntime-web/wasm';

const BASE = import.meta.env.BASE_URL;
ort.env.wasm.wasmPaths = new URL(`${BASE}ort/`, document.baseURI).href; // absolute, not relative to the JS bundle
ort.env.wasm.numThreads = 1; // GitHub Pages is not cross-origin isolated, so no threads
// Inference runs on the main thread; a clip takes well under a second.

export const SAMPLE_RATE = 16000;
export const MAX_SECONDS = 20;

export async function loadModel(onProgress) {
  const res = await fetch(`${BASE}model/ecapa_tdnn.onnx`);
  if (!res.ok) throw new Error(`Could not download the model (HTTP ${res.status}).`);
  const total = Number(res.headers.get('content-length')) || 42_244_836;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(Math.min(1, got / total));
  }
  const bytes = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { bytes.set(c, off); off += c.length; }
  return ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
}

// Decode any browser-supported audio (wav, mp3, m4a, webm/ogg recordings) to mono 16 kHz.
export async function decodeTo16k(arrayBuffer) {
  // Decoding in a 16 kHz context avoids a second resampling step for 16 kHz files.
  let ctx;
  try { ctx = new AudioContext({ sampleRate: SAMPLE_RATE }); } catch { ctx = new AudioContext(); }
  const buf = await ctx.decodeAudioData(arrayBuffer);
  ctx.close();
  if (buf.sampleRate === SAMPLE_RATE && buf.numberOfChannels === 1)
    return buf.getChannelData(0).slice(0, MAX_SECONDS * SAMPLE_RATE);
  const frames = Math.ceil(buf.duration * SAMPLE_RATE);
  const off = new OfflineAudioContext(1, frames, SAMPLE_RATE); // downmixes and resamples
  const src = off.createBufferSource();
  src.buffer = buf;
  src.connect(off.destination);
  src.start();
  const out = await off.startRendering();
  return out.getChannelData(0).slice(0, MAX_SECONDS * SAMPLE_RATE);
}

export async function embed(session, wav) {
  const out = await session.run({ wav: new ort.Tensor('float32', wav, [1, wav.length]) });
  return out.embedding.data;
}

export function cosine(a, b) {
  let d = 0, x = 0, y = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; }
  return d / Math.sqrt(x * y);
}

// Speech activity check: fraction of 25 ms frames well above the quietest frames.
export function speechSeconds(wav) {
  const n = 400, e = [];
  for (let i = 0; i + n <= wav.length; i += n) {
    let s = 0;
    for (let j = i; j < i + n; j++) s += wav[j] * wav[j];
    e.push(10 * Math.log10(s / n + 1e-10));
  }
  if (!e.length) return 0;
  const floor = [...e].sort((a, b) => a - b)[Math.floor(e.length * 0.1)];
  return e.filter((v) => v > floor + 15 && v > -55).length * 0.025;
}
