import { useEffect, useRef, useState } from 'react';
import SAMPLES from './samples.json';
import { MAX_SECONDS, cosine, decodeTo16k, embed, loadModel, speechSeconds } from './model.js';

// Equal-error-rate threshold of raw ECAPA-TDNN cosine scores on all RAVDESS trials
// (EER 8.7%). Above it, the model's best guess is "same speaker".
const THRESHOLD = 0.258;
const BASE = import.meta.env.BASE_URL;
const PAPER = 'https://dinesh-0707.github.io/portfolio/research/Navaneethan_Emotional_Mismatch_Speaker_Verification.pdf';
const CODE = 'https://github.com/Dinesh-0707/emotion-speaker-verification';

const cap = (s) => s[0].toUpperCase() + s.slice(1);
const sampleLabel = (s) =>
  `Actor ${s.actor} (${s.gender}) · ${cap(s.emotion)}${s.intensity === 'strong' ? ', strong' : ''} · "${s.sentence}"`;
const byFile = (f) => SAMPLES.find((s) => s.file === f);

const EXAMPLES = [
  { label: 'Same speaker, both neutral', a: 'ravdess_a11_neutral_s01.wav', b: 'ravdess_a11_neutral_s02.wav' },
  { label: 'Same speaker, neutral vs strong anger', a: 'ravdess_a11_neutral_s02.wav', b: 'ravdess_a11_angry_strong.wav' },
  { label: 'Same speaker, neutral vs strong fear', a: 'ravdess_a20_neutral_s02.wav', b: 'ravdess_a20_fearful_strong.wav' },
  { label: 'Different speakers, both neutral', a: 'ravdess_a11_neutral_s01.wav', b: 'ravdess_a13_neutral_s01.wav' },
];

async function sampleClip(file) {
  const res = await fetch(`${BASE}samples/${file}`);
  const buf = await res.arrayBuffer();
  return { name: sampleLabel(byFile(file)), sample: file, url: `${BASE}samples/${file}`, wav: await decodeTo16k(buf) };
}

function Recorder({ onDone, disabled }) {
  const [rec, setRec] = useState(null);
  const [secs, setSecs] = useState(0);
  const [err, setErr] = useState('');
  const timer = useRef();

  async function start() {
    setErr('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      const parts = [];
      mr.ondataavailable = (e) => parts.push(e.data);
      mr.onstop = async () => {
        clearInterval(timer.current);
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(parts, { type: mr.mimeType });
        setRec(null);
        onDone(blob, 'Your recording');
      };
      mr.start();
      setRec(mr);
      setSecs(0);
      const t0 = Date.now();
      timer.current = setInterval(() => {
        const s = (Date.now() - t0) / 1000;
        setSecs(s);
        if (s >= MAX_SECONDS) mr.stop();
      }, 200);
    } catch {
      setErr('Microphone access was blocked or is not available.');
    }
  }

  useEffect(() => () => clearInterval(timer.current), []);

  return (
    <>
      {rec ? (
        <button className="btn rec on" onClick={() => rec.stop()}>■ Stop ({secs.toFixed(0)}s)</button>
      ) : (
        <button className="btn rec" onClick={start} disabled={disabled}>● Record</button>
      )}
      {err && <p className="err">{err}</p>}
    </>
  );
}

function Slot({ id, clip, setClip, busy }) {
  const fileInput = useRef();
  const [err, setErr] = useState('');

  async function fromBlob(blob, name) {
    setErr('');
    try {
      const wav = await decodeTo16k(await blob.arrayBuffer());
      setClip({ name, url: URL.createObjectURL(blob), wav });
    } catch {
      setErr('That file could not be read as audio. Try WAV, MP3 or M4A.');
    }
  }

  async function pick(file) {
    if (!file) return;
    setErr('');
    try { setClip(await sampleClip(file)); } catch { setErr('Could not load that sample.'); }
  }

  const dur = clip ? clip.wav.length / 16000 : 0;
  const speech = clip ? speechSeconds(clip.wav) : 0;

  return (
    <div className="card slot">
      <p className="eyebrow">Recording {id}</p>
      <label className="field">
        <span>Sample clip</span>
        <select value={clip?.sample || ''} onChange={(e) => pick(e.target.value)} disabled={busy}>
          <option value="">Choose a RAVDESS clip…</option>
          {SAMPLES.map((s) => <option key={s.file} value={s.file}>{sampleLabel(s)}</option>)}
        </select>
      </label>
      <div className="row">
        <Recorder onDone={fromBlob} disabled={busy} />
        <button className="btn" onClick={() => fileInput.current.click()} disabled={busy}>Upload audio</button>
        <input ref={fileInput} type="file" accept="audio/*" hidden
          onChange={(e) => { const f = e.target.files[0]; if (f) fromBlob(f, f.name); e.target.value = ''; }} />
      </div>
      {err && <p className="err">{err}</p>}
      {clip && (
        <div className="clip">
          <p className="clip-name">{clip.name}</p>
          <audio controls src={clip.url} />
          <p className="meta">{dur.toFixed(1)} s{dur >= MAX_SECONDS ? ` (first ${MAX_SECONDS} s used)` : ''} · about {speech.toFixed(1)} s of speech</p>
          {speech < 1 && <p className="warn">Very little speech detected. Scores from very short or silent clips are unreliable.</p>}
        </div>
      )}
    </div>
  );
}

function Result({ score, a, b }) {
  const pos = Math.max(0, Math.min(1, (score + 0.2) / 1.2)); // map [-0.2, 1] to the bar
  const tpos = (THRESHOLD + 0.2) / 1.2;
  const same = score >= THRESHOLD;
  const sa = a.sample && byFile(a.sample), sb = b.sample && byFile(b.sample);
  const emotionMismatch = sa && sb && sa.actor === sb.actor && sa.emotion !== sb.emotion;
  return (
    <div className="card result" aria-live="polite">
      <div className="score-row">
        <div>
          <p className="eyebrow">Similarity score</p>
          <p className="score">{score.toFixed(3)}</p>
        </div>
        <p className={`verdict ${same ? 'yes' : 'no'}`}>{same ? 'Likely the same speaker' : 'Likely different speakers'}</p>
      </div>
      <div className="bar" role="img" aria-label={`Score ${score.toFixed(2)} against threshold ${THRESHOLD}`}>
        <div className="fill" style={{ width: `${pos * 100}%` }} />
        <div className="thr" style={{ left: `${tpos * 100}%` }}><span>threshold {THRESHOLD}</span></div>
      </div>
      <p className="explain">
        The score is the cosine similarity between the two 192-number voice embeddings (1 = identical).
        The threshold is where false accepts and false rejects are equally common on RAVDESS (8.7% each).
        It is a research demo, not forensic evidence.
      </p>
      {emotionMismatch && (
        <p className="note">
          Same actor, different emotions. In the study, emotional mismatch roughly doubled the error rate,
          mainly by lowering scores like this one for genuine same-speaker pairs.
          {!same && ' Here the drop pushed a genuine pair below the threshold: a false rejection.'}
        </p>
      )}
    </div>
  );
}

export default function App() {
  const [session, setSession] = useState(null);
  const [progress, setProgress] = useState(0);
  const [loadErr, setLoadErr] = useState('');
  const [a, setA] = useState(null);
  const [b, setB] = useState(null);
  const [busy, setBusy] = useState(false);
  const [score, setScore] = useState(null);
  const [runErr, setRunErr] = useState('');
  const [ms, setMs] = useState(0);

  useEffect(() => {
    loadModel(setProgress).then(setSession).catch((e) => setLoadErr(e.message || 'The model failed to load.'));
  }, []);

  useEffect(() => { setScore(null); }, [a, b]);

  async function compare() {
    setBusy(true); setRunErr('');
    try {
      const t0 = performance.now();
      const [ea, eb] = [await embed(session, a.wav), await embed(session, b.wav)];
      setScore(cosine(ea, eb));
      setMs(performance.now() - t0);
    } catch (e) {
      setRunErr(`Comparison failed: ${e.message || e}`);
    }
    setBusy(false);
  }

  async function example(ex) {
    setBusy(true);
    try { const [ca, cb] = await Promise.all([sampleClip(ex.a), sampleClip(ex.b)]); setA(ca); setB(cb); }
    finally { setBusy(false); }
  }

  return (
    <main>
      <header>
        <p className="eyebrow">Speaker verification demo</p>
        <h1>Same speaker or not?</h1>
        <p className="lede">
          Compare two voice recordings with ECAPA-TDNN, the speaker-recognition model studied in my
          research on emotional mismatch. The model runs entirely in your browser: your audio never leaves this page.
        </p>
        <p className="links"><a href={PAPER}>Read the paper</a> · <a href={CODE}>Code</a> · <a href="https://dinesh-0707.github.io/portfolio/">Portfolio</a></p>
      </header>

      <div className={`status ${session ? 'ready' : ''}`}>
        {loadErr ? <span className="err">{loadErr} Please refresh the page.</span>
          : session ? <span>Model ready (runs locally)</span>
          : <><span>Loading the model, 42 MB, once… {Math.round(progress * 100)}%</span>
              <span className="mini"><span style={{ width: `${progress * 100}%` }} /></span></>}
      </div>

      <section>
        <p className="eyebrow">Try an example</p>
        <div className="examples">
          {EXAMPLES.map((ex) => <button key={ex.label} className="btn ghost" onClick={() => example(ex)} disabled={busy}>{ex.label}</button>)}
        </div>
      </section>

      <section className="slots">
        <Slot id="A" clip={a} setClip={setA} busy={busy} />
        <Slot id="B" clip={b} setClip={setB} busy={busy} />
      </section>

      <div className="go">
        <button className="btn primary" onClick={compare} disabled={!session || !a || !b || busy}>
          {busy ? 'Working…' : 'Compare voices'}
        </button>
        {!session && !loadErr && <span className="meta">Waiting for the model…</span>}
        {score !== null && <span className="meta">Computed in {(ms / 1000).toFixed(1)} s on this device</span>}
      </div>
      {runErr && <p className="err">{runErr}</p>}
      {score !== null && <Result score={score} a={a} b={b} />}

      <section className="about">
        <h2>What this shows</h2>
        <p>
          Speaker-verification models turn a recording into an embedding, a fingerprint of how someone sounds,
          and compare two embeddings. In my study of 115 actors and over two million comparisons, these
          fingerprints shifted when the same person spoke with a different emotion, especially strong anger
          or fear. Try the examples above: the same actor usually scores lower when one clip is emotional.
        </p>
        <h2>How it works</h2>
        <ul>
          <li>Audio is decoded and resampled to 16 kHz mono in the browser (first {MAX_SECONDS} seconds used).</li>
          <li>The pretrained SpeechBrain ECAPA-TDNN model (VoxCeleb) was exported to ONNX, including its filterbank
            features, and runs with ONNX Runtime Web. Its embeddings match the original PyTorch model (cosine similarity above 0.9999).</li>
          <li>Scores are compared with a fixed threshold from the RAVDESS evaluation; no calibration to your microphone is applied.</li>
        </ul>
        <h2>Limits</h2>
        <ul>
          <li>Short clips (under about 2 seconds of speech), noise, music and phone audio make scores unreliable.</li>
          <li>The threshold comes from acted studio recordings, so it may not suit your recordings.</li>
          <li>This is a teaching and research demo. It must not be used to identify people or as evidence.</li>
        </ul>
        <h2>Credits</h2>
        <p className="credits">
          Model: SpeechBrain <code>spkrec-ecapa-voxceleb</code> (Apache 2.0). Sample clips: RAVDESS,
          Livingstone &amp; Russo (2018), CC BY-NC-SA 4.0, resampled to 16 kHz. Built by Dinesh Navaneethan from his MSc dissertation and follow-on research.
        </p>
      </section>
    </main>
  );
}
