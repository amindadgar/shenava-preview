// Shenava Rizeh v1.5 streaming engine: downloads (and caches) the ONNX files, extracts features and runs the
// streaming loop. Messages in: load, audio, flush, reset. Messages out: progress, ready, text, stats, error.
// Engines run on the page's main thread: onnxruntime-web's multi-threaded wasm reliably starts
// there, while starting it inside a Web Worker hangs in some browsers.
import * as ort from './vendor/ort.wasm.min.mjs';
import { RizehFbank } from './dsp.js';

ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;

// All engines share one onnxruntime-web instance, which must not run two calls at once:
// every create/run/release goes through this lock, so the models take turns.
let ortLock = Promise.resolve();
function locked(fn) { const p = ortLock.then(fn); ortLock = p.catch(() => {}); return p; }
const create = (bytes, opts) => locked(() => ort.InferenceSession.create(bytes, opts));
const run = (sess, feeds) => locked(() => sess.run(feeds));

const HF = 'https://huggingface.co/Reza2kn';
export const MODELS = {
  rizeh: {
    base: `${HF}/Shenava-Rizeh-v1.5-sherpa-onnx/resolve/main/`,
    variants: {
      int8: { encoder: 'streaming/encoder.int8.onnx' },
      int4: { encoder: 'streaming/encoder.int4.onnx' },
    },
    shared: { decoder: 'decoder.int8.onnx', joiner: 'joiner.int8.onnx', tokens: 'tokens.txt' },
  },
};

async function fetchCached(url, label, onBytes) {
  let cache = null;
  try { cache = await caches.open('shenava-models-v1'); } catch { /* insecure context: no Cache API */ }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); onBytes(b.length, b.length, true); return b; }
  }
  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) throw new Error(`${label}: HTTP ${res.status}`);
  const total = +res.headers.get('content-length') || 0;
  const reader = res.body.getReader(); const parts = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; onBytes(got, total, false);
  }
  const out = new Uint8Array(got); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  if (cache) { try { await cache.put(url, new Response(out.slice())); } catch { /* quota: keep going uncached */ } }
  return out;
}

function parseTokens(txt) {
  const pieces = [];
  for (const line of txt.split('\n')) {
    if (!line) continue;
    const i = line.lastIndexOf(' ');
    pieces[+line.slice(i + 1)] = line.slice(0, i);
  }
  return pieces;
}

export function createEngine(emit) {
const post = (type, data = {}) => emit({ type, ...data });
let M = null; // active model state
let queue = Promise.resolve();
const enqueue = fn => (queue = queue.then(fn).catch(e => post('error', { message: String(e && e.message || e) })));
// time this engine spends inside onnxruntime, excluding turns waiting for the other model
let busy = 0;
const run = (sess, feeds) => locked(async () => { const t = performance.now(); try { return await sess.run(feeds); } finally { busy += performance.now() - t; } });

async function load({ model, variant, threads }) {
  const t0 = performance.now();
  ort.env.wasm.numThreads = threads;
  const spec = MODELS[model];
  const files = { ...spec.variants[variant], ...spec.shared };
  const names = Object.keys(files), got = {}, tot = {}, cached = {};
  const report = () => post('progress', {
    loaded: names.reduce((s, k) => s + (got[k] || 0), 0),
    total: names.reduce((s, k) => s + (tot[k] || 0), 0),
    cached: names.every(k => cached[k]),
  });
  const bytes = {};
  await Promise.all(names.map(async k => {
    bytes[k] = await fetchCached(spec.base + files[k], files[k], (g, t, c) => { got[k] = g; tot[k] = t || g; cached[k] = c; report(); });
  }));
  const tDownload = performance.now() - t0;
  post('progress', { phase: 'init' });
  const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  const pieces = parseTokens(new TextDecoder().decode(bytes.tokens));
  if (model === 'rizeh') {
    const states = await (await fetch(new URL('./rizeh_states.json', import.meta.url))).json();
    M = {
      model, pieces, states,
      enc: await create(bytes.encoder, opts),
      dec: await create(bytes.decoder, opts),
      joi: await create(bytes.joiner, opts),
    };
  }
  await reset();
  post('ready', { downloadMs: tDownload, initMs: performance.now() - t0 - tDownload, threads });
}

// --------------------------- Rizeh v1.5 (Zipformer2 RNN-T) ---------------------------
const RT = 45, RCH = 32;
const ALLOWED = (() => { const a = new Uint8Array(2080); for (let i = 0; i < 2080; i++) a[i] = (i < 32 || i >= 1056) ? 1 : 0; return a; })();

async function rizehReset() {
  M.feat = new RizehFbank(); M.c = 0; M.toks = []; M.ctx = [0, 0];
  M.cache = {};
  for (const [name, dt, shape] of M.states) {
    const size = shape.reduce((a, b) => a * b, 1);
    M.cache[name] = dt === 'i64' ? new ort.Tensor('int64', new BigInt64Array(size), shape) : new ort.Tensor('float32', new Float32Array(size), shape);
  }
  M.dout = await rizehDecoder();
}
async function rizehDecoder() {
  const y = new ort.Tensor('int64', BigInt64Array.from(M.ctx.map(BigInt)), [1, 2]);
  return (await run(M.dec, { y })).decoder_out;
}
async function rizehChunk(x) {
  const out = await run(M.enc, { x: new ort.Tensor('float32', x, [1, RT, 80]), ...M.cache });
  for (const name of Object.keys(M.cache)) M.cache[name] = out['new_' + name];
  const eo = out.encoder_out, T = eo.dims[1], d = eo.data;
  let changed = false;
  for (let t = 0; t < T; t++) {
    const e = new ort.Tensor('float32', d.slice(t * 512, (t + 1) * 512), [1, 512]);
    const lg = (await run(M.joi, { encoder_out: e, decoder_out: M.dout })).logit.data;
    let best = 0, bv = -Infinity;
    for (let k = 0; k < 2080; k++) if (ALLOWED[k] && lg[k] > bv) { bv = lg[k]; best = k; }
    if (best !== 0) { M.toks.push(best); M.ctx = [M.ctx[1], best]; M.dout = await rizehDecoder(); changed = true; }
  }
  return changed;
}
async function rizehStep(final) {
  const F = M.feat.frames, b0 = busy; let changed = false, chunks = 0;
  const runChunk = async x => { changed = (await rizehChunk(x)) || changed; chunks++; };
  while (M.c * RCH + RT <= F.length) {
    const x = new Float32Array(RT * 80);
    for (let i = 0; i < RT; i++) x.set(F[M.c * RCH + i], i * 80);
    await runChunk(x); M.c++;
  }
  if (final && M.c === 0 && F.length) { // clip shorter than one chunk: pad it
    const x = new Float32Array(RT * 80);
    for (let i = 0; i < Math.min(RT, F.length); i++) x.set(F[i], i * 80);
    await runChunk(x); M.c++;
  }
  return { changed, chunks, ms: busy - b0, processedSec: M.c * RCH / 100, chunkSec: 0.32 };
}
const rizehText = () => M.toks.map(k => M.pieces[k]).join('').replaceAll('▁', ' ').trim();

// --------------------------------- dispatch ---------------------------------
async function reset() { await rizehReset(); }
async function step(final) {
  const r = await rizehStep(final);
  if (r.chunks) post('stats', { chunks: r.chunks, ms: r.ms, processedSec: r.processedSec, chunkSec: r.chunkSec });
  if (r.changed || final) post('text', { text: rizehText(), final });
}

return { handle(data) {
  if (data.type === 'load') enqueue(() => load(data));
  else if (data.type === 'reset') enqueue(reset);
  else if (data.type === 'dispose') enqueue(async () => {
    if (!M) return;
    for (const k of ['enc', 'dec', 'joi']) if (M[k]) { const x = M[k]; await locked(() => x.release()); }
    M = null;
  });
  else if (data.type === 'audio') enqueue(async () => { if (!M) return; M.feat.push(data.samples); await step(false); });
  else if (data.type === 'flush') enqueue(async () => {
    if (!M) return;
    M.feat.push(new Float32Array(12800)); // 0.8 s of silence so the last words come out
    M.feat.flush(); await step(true);
  });
} };
}
