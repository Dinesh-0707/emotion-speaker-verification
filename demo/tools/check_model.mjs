// Checks an ONNX export against SpeechBrain reference embeddings.
// Usage: node tools/check_model.mjs <model.onnx> <refdir>   (refdir holds N.f32 + ref.json)
import fs from 'node:fs';
import * as ort from 'onnxruntime-node';

const [model, dir] = process.argv.slice(2);
const refs = JSON.parse(fs.readFileSync(`${dir}/ref.json`));
const sess = await ort.InferenceSession.create(model);
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] ** 2; y += b[i] ** 2; } return d / Math.sqrt(x * y); };
const embs = [];
let worst = 1;
for (let i = 0; i < refs.length; i++) {
  const buf = fs.readFileSync(`${dir}/${i}.f32`);
  const wav = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
  const t0 = Date.now();
  const out = await sess.run({ wav: new ort.Tensor('float32', wav, [1, wav.length]) });
  const e = out.embedding.data; embs.push(e);
  const c = cos(e, refs[i].emb); worst = Math.min(worst, c);
  console.log(refs[i].file, (wav.length / 16000).toFixed(1) + 's', 'cos vs SpeechBrain', c.toFixed(6), (Date.now() - t0) + 'ms');
}
// pairwise score agreement
let maxd = 0;
for (let i = 0; i < refs.length; i++) for (let j = i + 1; j < refs.length; j++)
  maxd = Math.max(maxd, Math.abs(cos(embs[i], embs[j]) - cos(refs[i].emb, refs[j].emb)));
console.log('worst embedding cosine', worst.toFixed(6), '| max pairwise score difference', maxd.toFixed(5));
