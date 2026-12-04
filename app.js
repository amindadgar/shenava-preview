// Page logic: model loading, microphone / sample / file input, meters.
import { createEngine } from './engine.js';
const $ = id => document.getElementById(id);

// An engine behind a worker-like interface (postMessage / onmessage / terminate). Engines share one
// onnxruntime-web instance on the main thread; its runs are serialised, so models take turns.
class Engine {
  constructor() {
    this.dead = false; this.onmessage = null;
    this.e = createEngine(data => { if (!this.dead && this.onmessage) setTimeout(() => !this.dead && this.onmessage({ data }), 0); });
  }
  postMessage(msg) { if (!this.dead) this.e.handle(msg); }
  terminate() { this.e.handle({ type: 'dispose' }); this.dead = true; }
}

const MODELS = {
  rizeh: {
    name: 'Rizeh v1.5', blurb: '60M Zipformer2 RNN-T · 320 ms chunks · GPL-3.0',
    variants: { int8: { label: 'int8', mb: 65 }, int4: { label: 'int4', mb: 44 } }, def: 'int8', on: true,
  },
};
const SAMPLES = [
  { file: 'samples/fleurs-1.wav', label: 'FLEURS clip 1 (13 s)', ref: 'پدیده کشند سرخ وقتی رخ می‌دهد که تراکم کارنیا برویس، نوعی جاندار دریایی تک‌سلولی که به‌صورت طبیعی پدید می‌آید، بالاتر از حد عادی باشد.' },
  { file: 'samples/fleurs-2.wav', label: 'FLEURS clip 2 (10 s)', ref: 'توازن قدرت سیستمی بود که در آن دولت‌های اروپایی بدنبال برقراری حق حاکمیت در تمام دولت‌های اروپایی بودند.' },
];

const state = {}; // per model: { variant, enabled, worker, ready, ui, stats }
let session = null; // { kind, fedSec, t0, stop() }
let speed = 'rt';

const fmtMs = v => (v < 10 ? v.toFixed(1) : Math.round(v)) + ' ms';
const isoOK = self.crossOriginIsolated === true;
const cores = navigator.hardwareConcurrency || 2;

// ------------------------------------------------------------------ UI build
function buildModels() {
  $('models').innerHTML = Object.entries(MODELS).map(([id, m]) => `
    <div class="model" id="m-${id}">
      <div class="pick"><span><b>${m.name}</b><small>${m.blurb}</small></span></div>
      <div class="seg" role="group" aria-label="${m.name} precision">
        ${Object.entries(m.variants).map(([v, d]) => `<button data-m="${id}" data-v="${v}" aria-pressed="${v === m.def}">${d.label} · ${d.mb} MB</button>`).join('')}
      </div>
      <div class="status" id="st-${id}">Not loaded</div>
      <div class="bar" id="bar-${id}"><i></i></div>
    </div>`).join('');
  for (const id of Object.keys(MODELS)) state[id] = { variant: MODELS[id].def, enabled: MODELS[id].on };
  $('models').addEventListener('click', e => {
    const b = e.target.closest('button[data-m]'); if (!b) return;
    const id = b.dataset.m; state[id].variant = b.dataset.v;
    for (const x of b.parentElement.children) x.setAttribute('aria-pressed', x === b);
  });
  $('sample').innerHTML = SAMPLES.map((s, i) => `<option value="${i}">${s.label}</option>`).join('');
  $('device').textContent = `This device: ${cores} CPU threads · ${isoOK ? 'multi-threaded inference available' : 'single-threaded (page is not cross-origin isolated)'} · ${self.isSecureContext ? 'secure context' : 'not HTTPS: microphone and model cache unavailable'}`;
}

function buildResults() {
  const active = Object.keys(MODELS).filter(id => state[id].worker);
  $('results').innerHTML = active.map(id => `
    <article class="card res" id="r-${id}">
      <h3>${MODELS[id].name} <span id="rv-${id}"></span></h3>
      <div class="tx" id="tx-${id}" data-empty="Transcript appears here as you speak."></div>
      <div class="meters">
        <div class="m"><small>Per chunk</small><b id="mc-${id}">–</b></div>
        <div class="m"><small>p95 chunk</small><b id="mp-${id}">–</b></div>
        <div class="m"><small>Real-time factor</small><b id="mr-${id}">–</b></div>
        <div class="m"><small>Behind live</small><b id="ml-${id}">–</b></div>
        <div class="m"><small>Audio done</small><b id="ma-${id}">–</b></div>
        <div class="m"><small>Load</small><b id="mld-${id}">–</b></div>
      </div>
      <div class="ref" id="ref-${id}"></div>
    </article>`).join('');
  for (const id of active) {
    $('rv-' + id).textContent = `${state[id].variant} · ${state[id].threads} thread${state[id].threads > 1 ? 's' : ''}`;
    if (state[id].loadText) $('mld-' + id).textContent = state[id].loadText;
  }
}

// ------------------------------------------------------------------ workers
function loadModels() {
  const pick = Object.keys(MODELS).filter(id => state[id].enabled);
  stopSession();
  // one shared thread pool, fixed when the runtime first starts (models run one after the other)
  const per = isoOK ? Math.max(1, Math.min(4, cores)) : 1;
  for (const id of Object.keys(MODELS)) {
    const s = state[id];
    if (s.worker) { s.worker.terminate(); s.worker = null; s.ready = false; }
    $('bar-' + id).style.display = 'none';
    $('st-' + id).textContent = s.enabled ? 'Starting…' : 'Not loaded';
    if (!s.enabled) continue;
    s.threads = per; s.loadedVariant = s.variant; s.loadText = '';
    const w = new Engine();
    s.worker = w;
    w.onmessage = ({ data }) => onWorker(id, data);
    w.postMessage({ type: 'load', model: id, variant: s.variant, threads: per });
  }
  buildResults(); updateButtons();
}

function onWorker(id, d) {
  const s = state[id], st = $('st-' + id), bar = $('bar-' + id);
  if (d.type === 'progress') {
    if (d.phase === 'init') { st.textContent = 'Preparing the model…'; bar.style.display = 'none'; return; }
    bar.style.display = 'block';
    const pct = d.total ? Math.min(100, d.loaded / d.total * 100) : 0;
    bar.firstElementChild.style.width = pct + '%';
    st.textContent = d.cached ? 'Loading from this browser…' : `Downloading ${(d.loaded / 1e6).toFixed(1)} of ${(d.total / 1e6).toFixed(0)} MB`;
  } else if (d.type === 'ready') {
    s.ready = true; bar.style.display = 'none';
    s.loadText = `${((d.downloadMs + d.initMs) / 1000).toFixed(1)} s`;
    st.innerHTML = `<span class="good">Ready</span> · fetched in ${(d.downloadMs / 1000).toFixed(1)} s, prepared in ${(d.initMs / 1000).toFixed(1)} s`;
    const el = $('mld-' + id); if (el) el.textContent = s.loadText;
    updateButtons();
  } else if (d.type === 'error') {
    st.innerHTML = `<span class="badc">Error:</span> ${escapeHtml(d.message)}`; bar.style.display = 'none';
  } else if (d.type === 'text') {
    const tx = $('tx-' + id); if (!tx) return;
    tx.textContent = d.text; tx.scrollTop = tx.scrollHeight;
    if (d.final) { s.done = true; maybeFinish(); }
  } else if (d.type === 'stats') {
    const k = s.stats; if (!k) return;
    const per = d.ms / d.chunks;
    for (let i = 0; i < d.chunks; i++) k.times.push(per);
    k.ms += d.ms; k.chunks += d.chunks; k.processed = d.processedSec; k.chunkSec = d.chunkSec;
    renderStats(id);
  }
}

function renderStats(id) {
  const k = state[id].stats; if (!k || !k.chunks || !$('mc-' + id)) return;
  const sorted = [...k.times].sort((a, b) => a - b), p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
  const rtf = k.ms / 1000 / (k.chunks * k.chunkSec);
  const fed = session ? session.fedSec : (k.fed ?? k.processed);
  const lag = Math.max(0, fed - k.processed - k.chunkSec); // one chunk of buffering is inherent
  $('mc-' + id).textContent = fmtMs(k.ms / k.chunks);
  $('mp-' + id).textContent = fmtMs(p95);
  const r = $('mr-' + id); r.textContent = rtf.toFixed(2) + '×'; r.className = rtf < 0.5 ? 'good' : rtf < 1 ? 'warnc' : 'badc';
  const l = $('ml-' + id);
  if (session && session.kind !== 'fast') { l.textContent = lag.toFixed(1) + ' s'; l.className = lag < 0.5 ? 'good' : lag < 2 ? 'warnc' : 'badc'; }
  else if (session) { l.textContent = 'n/a'; l.className = ''; }
  $('ma-' + id).textContent = Math.min(k.processed, fed).toFixed(1) + ' s'; // excludes the end-of-speech padding
}

const escapeHtml = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const readyModels = () => Object.keys(MODELS).filter(id => state[id].worker && state[id].ready);

function updateButtons() {
  const any = readyModels().length > 0;
  // Buttons stay tappable while no model is ready; tapping them explains what to do (needModel).
  $('mic').disabled = !!(session && session.kind !== 'mic');
  $('play').disabled = !!session;
  $('file').disabled = !any || !!session;
  $('fileLbl').setAttribute('aria-disabled', String(!!session));
  $('fileLbl').style.opacity = session ? .45 : 1;
  for (const b of ['mic', 'play']) $(b).classList.toggle('waiting', !any && !session);
  $('fileLbl').classList.toggle('waiting', !any && !session);
  $('mic').textContent = session && session.kind === 'mic' ? 'Stop microphone' : 'Start microphone';
  $('mic').classList.toggle('rec', !!(session && session.kind === 'mic'));
  $('play').textContent = session && session.kind !== 'mic' ? 'Running…' : 'Run sample';
  if (!any) $('hint').textContent = Object.values(state).some(s => s.worker) ? 'Loading the model… the buttons work once it says Ready. The first load downloads it once.' : 'First tap “Load model” above and wait until it says Ready.';
  else if (!session) $('hint').textContent = 'Speak Persian into the microphone, or run a sample clip. Real-time mode shows whether this device keeps up; fast mode measures raw speed.';
}

// Returns true (and points at step 1) when no model is ready yet.
function needModel() {
  if (readyModels().length) return false;
  const loading = Object.values(state).some(s => s.worker);
  $('hint').textContent = loading
    ? 'Still loading the model. Wait until step 1 says Ready, then tap again.'
    : 'The model is not loaded yet. Tap “Load model” in step 1, wait for Ready, then tap again.';
  $('hint').classList.remove('flash'); void $('hint').offsetWidth; $('hint').classList.add('flash');
  if (!loading) { $('load').scrollIntoView({ behavior: 'smooth', block: 'center' }); $('load').focus({ preventScroll: true }); }
  return true;
}

// ------------------------------------------------------------------ sessions
function beginSession(kind, refText) {
  session = { kind, fedSec: 0, t0: performance.now() };
  for (const id of readyModels()) {
    const s = state[id]; s.done = false; s.stats = { times: [], ms: 0, chunks: 0, processed: 0, chunkSec: 0.32 };
    s.worker.postMessage({ type: 'reset' });
    $('tx-' + id).textContent = '';
    for (const p of ['mc', 'mp', 'mr', 'ml', 'ma']) { const e = $(`${p}-${id}`); e.textContent = '–'; e.className = ''; }
    $('ref-' + id).textContent = refText ? 'متن مرجع: ' + refText : '';
  }
  updateButtons();
}
function feed(samples) {
  if (!session) return;
  session.fedSec += samples.length / 16000;
  for (const id of readyModels()) state[id].worker.postMessage({ type: 'audio', samples });
}
function endSession() {
  if (!session || session.ending) return;
  session.ending = true;
  for (const id of readyModels()) state[id].worker.postMessage({ type: 'flush' });
  $('hint').textContent = 'Finishing…';
}
function maybeFinish() {
  if (!session || !session.ending) return;
  if (!readyModels().every(id => state[id].done)) return;
  const wall = (performance.now() - session.t0) / 1000, kind = session.kind, fed = session.fedSec;
  session.cleanup && session.cleanup();
  session = null;
  for (const id of readyModels()) { state[id].stats.fed = fed; renderStats(id); }
  updateButtons();
  $('hint').textContent = kind === 'fast'
    ? `Done: ${fed.toFixed(1)} s of audio transcribed in ${wall.toFixed(1)} s by the model.`
    : 'Done. Start again any time.';
}
function stopSession() { if (session) { session.cleanup && session.cleanup(); session = null; } }

// streaming box-filter resampler to 16 kHz (only used if the browser refuses a 16 kHz context)
class Resampler {
  constructor(rate) { this.r = rate / 16000; this.pos = 0; this.carry = new Float32Array(0); }
  run(x) {
    if (this.r === 1) return x;
    const a = new Float32Array(this.carry.length + x.length); a.set(this.carry); a.set(x, this.carry.length);
    const out = []; let p = this.pos;
    while (p + this.r <= a.length) {
      const s = Math.floor(p), e = Math.floor(p + this.r); let acc = 0;
      for (let i = s; i < e; i++) acc += a[i];
      out.push(acc / Math.max(1, e - s)); p += this.r;
    }
    const keep = Math.floor(p); this.carry = a.slice(keep); this.pos = p - keep;
    return Float32Array.from(out);
  }
}

// Audio contexts are created synchronously inside the tap/click (iOS Safari keeps a context
// created after an await suspended), then resumed once the async work is done.
function newContext(opts) { try { return new AudioContext(opts); } catch { return null; } }

async function startMic() {
  let ctx = newContext({ sampleRate: 16000 }) || newContext();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true } });
  } catch (e) {
    $('hint').textContent = self.isSecureContext ? 'Microphone permission was refused.' : 'The microphone only works over HTTPS (or on localhost).';
    if (ctx) ctx.close();
    return;
  }
  let src;
  try { src = ctx.createMediaStreamSource(stream); }
  catch { ctx.close(); ctx = new AudioContext(); src = ctx.createMediaStreamSource(stream); } // e.g. Firefox: mic rate must match
  await ctx.resume().catch(() => {});
  await ctx.audioWorklet.addModule(new URL('./mic-worklet.js', import.meta.url));
  const tap = new AudioWorkletNode(ctx, 'tap'), mute = ctx.createGain(); mute.gain.value = 0;
  src.connect(tap); tap.connect(mute); mute.connect(ctx.destination);
  const rs = new Resampler(ctx.sampleRate);
  beginSession('mic', '');
  tap.port.onmessage = e => feed(rs.run(e.data));
  session.cleanup = () => { tap.port.onmessage = null; stream.getTracks().forEach(t => t.stop()); ctx.close(); };
  session.stopMic = () => { tap.port.onmessage = null; stream.getTracks().forEach(t => t.stop()); endSession(); };
  $('hint').textContent = `Listening (${ctx.sampleRate === 16000 ? '16 kHz' : ctx.sampleRate + ' Hz, resampled'}). Speak Persian; press Stop when done.`;
  updateButtons();
}

// decodeAudioData resamples to its context's rate, so decoding in a 16 kHz offline context gives
// 16 kHz directly (and bit-exact samples for 16 kHz files); channels are averaged to mono.
async function decode16k(buf) {
  const audio = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(buf.slice(0));
  const pcm = new Float32Array(audio.length);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const ch = audio.getChannelData(c);
    for (let i = 0; i < pcm.length; i++) pcm[i] += ch[i] / audio.numberOfChannels;
  }
  return { pcm, audio };
}

async function runAudio(buf, refText, ctx) {
  let dec;
  try { dec = await decode16k(buf); } catch { $('hint').textContent = 'This browser could not decode that file.'; if (ctx) ctx.close(); return; }
  const { pcm, audio } = dec;
  if (speed === 'fast') {
    if (ctx) ctx.close();
    beginSession('fast', refText);
    for (let i = 0; i < pcm.length; i += 16000) feed(pcm.slice(i, i + 16000));
    endSession();
    return;
  }
  // Playback is best effort; the feed is paced by the wall clock so it never stalls.
  let src = null;
  if (ctx) {
    await ctx.resume().catch(() => {});
    src = ctx.createBufferSource(); src.buffer = audio; src.connect(ctx.destination); src.start();
  }
  beginSession('file', refText);
  const t0 = performance.now();
  let sent = 0;
  const timer = setInterval(() => {
    const upto = Math.min(pcm.length, Math.floor((performance.now() - t0) / 1000 * 16000));
    if (upto > sent) { feed(pcm.slice(sent, upto)); sent = upto; }
    if (sent >= pcm.length) { clearInterval(timer); endSession(); }
  }, 100);
  session.cleanup = () => { clearInterval(timer); try { src && src.stop(); } catch {} if (ctx) ctx.close(); };
  $('hint').textContent = 'Playing and transcribing in real time…';
}

// ------------------------------------------------------------------ events
buildModels(); updateButtons();
$('load').onclick = loadModels;
$('clear').onclick = async () => {
  try { await caches.delete('shenava-models-v1'); $('hint').textContent = 'Downloaded model files were removed from this browser.'; }
  catch { $('hint').textContent = 'This browser has no model cache to clear.'; }
};
$('mic').onclick = () => { if (session && session.kind === 'mic') session.stopMic(); else if (!session && !needModel()) startMic(); };
$('fileLbl').addEventListener('click', e => { if (!session && needModel()) e.preventDefault(); });
$('play').onclick = async () => {
  if (needModel()) return;
  const s = SAMPLES[+$('sample').value], ctx = speed === 'rt' ? newContext() : null;
  const buf = await (await fetch(s.file)).arrayBuffer();
  runAudio(buf, s.ref, ctx);
};
$('file').onchange = async e => {
  const f = e.target.files[0], ctx = speed === 'rt' ? newContext() : null; e.target.value = '';
  if (f) runAudio(await f.arrayBuffer(), '', ctx); else if (ctx) ctx.close();
};
$('speed').onclick = e => {
  const b = e.target.closest('button'); if (!b) return; speed = b.dataset.v;
  for (const x of $('speed').children) x.setAttribute('aria-pressed', x === b);
};
setInterval(() => { if (session) for (const id of readyModels()) renderStats(id); }, 500);
