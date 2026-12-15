// Page logic: language, model loading, microphone / file input, meters.
import { createEngine } from './engine.js';
import { STRINGS } from './i18n.js';
const $ = id => document.getElementById(id);

// ------------------------------------------------------------------ language
// ?lang=fa or ?lang=en wins, then the last choice on this browser, then the browser's language.
function pickLang() {
  const q = new URLSearchParams(location.search).get('lang');
  if (q in STRINGS) return q;
  try { const s = localStorage.getItem('lang'); if (s in STRINGS) return s; } catch {}
  return (navigator.languages || [navigator.language]).some(l => /^fa\b/i.test(l || '')) ? 'fa' : 'en';
}
let lang = pickLang();
const FA_DIGITS = '۰۱۲۳۴۵۶۷۸۹';
// Numbers in the page's script: Persian digits and decimal separator in Farsi.
const num = (v, d = 0) => { const s = typeof v === 'number' ? v.toFixed(d) : String(v); return lang === 'fa' ? s.replace(/\d/g, c => FA_DIGITS[c]).replace(/\./g, '٫') : s; };
// A var given as [number, decimals] is formatted when drawn, so stored messages follow a language switch.
const t = (k, vars) => (STRINGS[lang][k] ?? STRINGS.en[k] ?? k).replace(/\{(\w+)\}/g, (_, n) => { const v = vars?.[n]; return Array.isArray(v) ? num(...v) : v ?? ''; });
// Latin labels (int8) isolated so they keep their place inside Persian text.
const ltr = s => `\u2066${s}\u2069`;
const escapeHtml = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// ------------------------------------------------------------------ engine
// The engine runs on the main thread (onnxruntime-web's threaded build hangs inside workers);
// messages are delivered asynchronously so the UI code reads like a worker client.
class Engine {
  constructor() {
    this.dead = false; this.onmessage = null;
    this.e = createEngine(data => { if (!this.dead && this.onmessage) setTimeout(() => !this.dead && this.onmessage({ data }), 0); });
  }
  postMessage(msg) { if (!this.dead) this.e.handle(msg); }
  terminate() { this.e.handle({ type: 'dispose' }); this.dead = true; }
}

const VARIANTS = { int8: 65, int4: 44 }; // MB fetched
const isoOK = self.crossOriginIsolated === true;
const cores = navigator.hardwareConcurrency || 2;
const threads = isoOK ? Math.max(1, Math.min(4, cores)) : 1;

const m = { variant: 'int8', engine: null, ready: false, done: false, stats: null, loaded: null };
let session = null; // { kind: 'mic'|'file'|'fast', fedSec, t0, ending, cleanup(), stopMic() }
let speed = 'rt';
// What the status line, progress bar and hint currently say, kept as keys so a language switch can redraw them.
let status = { key: 'notLoaded' }, hint = { key: 'hintFirst' };

// ------------------------------------------------------------------ rendering
function renderStatus() {
  const st = $('status'), bar = $('bar');
  bar.style.display = status.pct != null ? 'block' : 'none';
  if (status.pct != null) bar.firstElementChild.style.width = status.pct + '%';
  if (status.key === 'ready') st.innerHTML = `<span class="good">${t('ready')}</span> · ${escapeHtml(t('readyDetail', status.vars))}`;
  else if (status.key === 'error') st.innerHTML = `<span class="badc">${t('error')}</span> <bdi>${escapeHtml(status.msg)}</bdi>`;
  else st.textContent = t(status.key, status.vars);
}
const setStatus = s => { status = s; renderStatus(); };

function renderHint() { $('hint').textContent = t(hint.key, hint.vars); }
function setHint(key, vars, flash) {
  hint = { key, vars }; renderHint();
  if (flash) { const h = $('hint'); h.classList.remove('flash'); void h.offsetWidth; h.classList.add('flash'); }
}

const fmtMs = v => `${num(v, v < 10 ? 1 : 0)} ${t('ms')}`;
const fmtS = v => `${num(v, 1)} ${t('s')}`;

function renderStats() {
  const k = m.stats, r = $('mr'), l = $('ml');
  $('mld').textContent = m.loaded != null ? fmtS(m.loaded) : '–';
  if (!k || !k.chunks) return;
  const sorted = [...k.times].sort((a, b) => a - b), p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
  const rtf = k.ms / 1000 / (k.chunks * k.chunkSec);
  const fed = session ? session.fedSec : (k.fed ?? k.processed);
  const lag = Math.max(0, fed - k.processed - k.chunkSec); // one chunk of buffering is inherent
  $('mc').textContent = fmtMs(k.ms / k.chunks);
  $('mp').textContent = fmtMs(p95);
  r.textContent = num(rtf, 2) + '×'; r.className = rtf < 0.5 ? 'good' : rtf < 1 ? 'warnc' : 'badc';
  if (k.kind !== 'fast') { l.textContent = fmtS(lag); l.className = lag < 0.5 ? 'good' : lag < 2 ? 'warnc' : 'badc'; }
  else { l.textContent = t('na'); l.className = ''; }
  $('ma').textContent = fmtS(Math.min(k.processed, fed)); // excludes the end-of-speech padding
}

function renderResultHead() {
  if (!m.engine) return;
  $('rv').textContent = threads > 1 ? t('threadsInfo', { v: ltr(m.loadedVariant), n: num(threads) }) : t('threadsInfo1', { v: ltr(m.loadedVariant) });
}

function updateButtons() {
  const ready = m.ready;
  // Buttons stay tappable while the model is not ready; tapping them explains what to do (needModel).
  $('mic').disabled = !!(session && session.kind !== 'mic');
  $('file').disabled = !ready || !!session;
  $('fileLbl').setAttribute('aria-disabled', String(!!session));
  $('fileLbl').style.opacity = session ? .45 : 1;
  for (const el of [$('mic'), $('fileLbl')]) el.classList.toggle('waiting', !ready && !session);
  const rec = !!(session && session.kind === 'mic');
  $('mic').textContent = t(rec ? 'micStop' : 'micStart');
  $('mic').classList.toggle('rec', rec);
  // The transcript can be cleared once a recording or file has finished, until the next one starts.
  $('clearTx').disabled = !!session || !$('tx').textContent;
  if (!ready) setHint(m.engine ? 'hintLoading' : 'hintFirst');
  else if (!session && (hint.key === 'hintLoading' || hint.key === 'hintFirst')) setHint('hintReady');
}

// Static text: [data-i18n] elements, attributes, the model card, footer, device line.
function applyLang() {
  const root = document.documentElement;
  root.lang = lang; root.dir = lang === 'fa' ? 'rtl' : 'ltr';
  document.title = t('pageTitle');
  for (const el of document.querySelectorAll('[data-i18n]')) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll('[data-i18n-title]')) el.title = t(el.dataset.i18nTitle);
  for (const el of document.querySelectorAll('[data-i18n-aria]')) el.setAttribute('aria-label', t(el.dataset.i18nAria));
  $('footer').innerHTML = t('footer'); // trusted markup from i18n.js
  $('langBtn').textContent = t('otherLang');
  $('langBtn').lang = lang === 'fa' ? 'en' : 'fa';
  for (const b of $('variants').children) b.textContent = `${ltr(b.dataset.v)} · ${t('mb', { n: num(VARIANTS[b.dataset.v]) })}`;
  $('device').textContent = t('device', { n: num(cores), threads: t(isoOK ? 'multi' : 'single'), secure: t(self.isSecureContext ? 'secure' : 'insecure') });
  $('tx').dataset.empty = t('txEmpty');
  renderStatus(); renderHint(); renderStats(); renderResultHead(); updateButtons();
}

// ------------------------------------------------------------------ model
function loadModel() {
  stopSession();
  if (m.engine) { m.engine.terminate(); m.engine = null; }
  Object.assign(m, { ready: false, loadedVariant: m.variant, loaded: null, stats: null });
  $('result').classList.remove('hidden');
  $('tx').textContent = '';
  for (const p of ['mc', 'mp', 'mr', 'ml', 'ma']) { $(p).textContent = '–'; $(p).className = ''; }
  setStatus({ key: 'starting' });
  const e = m.engine = new Engine();
  e.onmessage = ({ data }) => { if (e === m.engine) onEngine(data); };
  e.postMessage({ type: 'load', model: 'rizeh', variant: m.variant, threads });
  renderResultHead(); renderStats(); updateButtons();
}

function onEngine(d) {
  if (d.type === 'progress') {
    if (d.phase === 'init') return setStatus({ key: 'preparing' });
    const pct = d.total ? Math.min(100, d.loaded / d.total * 100) : 0;
    setStatus(d.cached ? { key: 'fromCache', pct } : { key: 'downloading', pct, vars: { a: [d.loaded / 1e6, 1], b: [d.total / 1e6, 0] } });
  } else if (d.type === 'ready') {
    m.ready = true; m.loaded = (d.downloadMs + d.initMs) / 1000;
    setStatus({ key: 'ready', vars: { a: [d.downloadMs / 1000, 1], b: [d.initMs / 1000, 1] } });
    renderStats(); updateButtons();
  } else if (d.type === 'error') {
    setStatus({ key: 'error', msg: d.message });
  } else if (d.type === 'text') {
    const tx = $('tx'); tx.textContent = d.text; tx.scrollTop = tx.scrollHeight;
    if (d.final) { m.done = true; maybeFinish(); }
  } else if (d.type === 'stats') {
    const k = m.stats; if (!k) return;
    const per = d.ms / d.chunks;
    for (let i = 0; i < d.chunks; i++) k.times.push(per);
    k.ms += d.ms; k.chunks += d.chunks; k.processed = d.processedSec; k.chunkSec = d.chunkSec;
    renderStats();
  }
}

// Returns true (and points at step 1) when the model is not ready yet.
function needModel() {
  if (m.ready) return false;
  setHint(m.engine ? 'hintStill' : 'hintNotLoaded', null, true);
  if (!m.engine) { $('load').scrollIntoView({ behavior: 'smooth', block: 'center' }); $('load').focus({ preventScroll: true }); }
  return true;
}

// ------------------------------------------------------------------ sessions
function beginSession(kind) {
  session = { kind, fedSec: 0, t0: performance.now() };
  m.done = false; m.stats = { kind, times: [], ms: 0, chunks: 0, processed: 0, chunkSec: 0.32 };
  m.engine.postMessage({ type: 'reset' });
  $('tx').textContent = '';
  for (const p of ['mc', 'mp', 'mr', 'ml', 'ma']) { $(p).textContent = '–'; $(p).className = ''; }
  updateButtons();
}
function feed(samples) {
  if (!session) return;
  session.fedSec += samples.length / 16000;
  m.engine.postMessage({ type: 'audio', samples });
}
function endSession() {
  if (!session || session.ending) return;
  session.ending = true;
  m.engine.postMessage({ type: 'flush' });
  setHint('finishing');
}
function maybeFinish() {
  if (!session || !session.ending || !m.done) return;
  const wall = (performance.now() - session.t0) / 1000, kind = session.kind, fed = session.fedSec;
  session.cleanup && session.cleanup();
  session = null;
  m.stats.fed = fed; renderStats();
  updateButtons();
  if (kind === 'fast') setHint('doneFast', { a: [fed, 1], b: [wall, 1] });
  else setHint('done');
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
  } catch {
    setHint(self.isSecureContext ? 'micRefused' : 'micHttps', null, true);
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
  const rs = new Resampler(ctx.sampleRate), rate = ctx.sampleRate;
  beginSession('mic');
  tap.port.onmessage = e => feed(rs.run(e.data));
  session.cleanup = () => { tap.port.onmessage = null; stream.getTracks().forEach(tr => tr.stop()); ctx.close(); };
  session.stopMic = () => { tap.port.onmessage = null; stream.getTracks().forEach(tr => tr.stop()); endSession(); };
  hint = { key: 'listening', vars: null };
  // the rate is itself translated, so redraw it through a getter on each language switch
  Object.defineProperty(hint, 'vars', { get: () => ({ rate: rate === 16000 ? t('rate16') : t('rateOther', { r: num(rate) }) }) });
  renderHint(); updateButtons();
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

async function runAudio(buf, ctx) {
  let dec;
  try { dec = await decode16k(buf); } catch { setHint('decodeFail', null, true); if (ctx) ctx.close(); return; }
  const { pcm, audio } = dec;
  if (speed === 'fast') {
    if (ctx) ctx.close();
    beginSession('fast');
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
  beginSession('file');
  const t0 = performance.now();
  let sent = 0;
  const timer = setInterval(() => {
    const upto = Math.min(pcm.length, Math.floor((performance.now() - t0) / 1000 * 16000));
    if (upto > sent) { feed(pcm.slice(sent, upto)); sent = upto; }
    if (sent >= pcm.length) { clearInterval(timer); endSession(); }
  }, 100);
  session.cleanup = () => { clearInterval(timer); try { src && src.stop(); } catch {} if (ctx) ctx.close(); };
  setHint('playing');
}

// ------------------------------------------------------------------ events
$('variants').addEventListener('click', e => {
  const b = e.target.closest('button[data-v]'); if (!b) return;
  m.variant = b.dataset.v;
  for (const x of $('variants').children) x.setAttribute('aria-pressed', x === b);
});
$('langBtn').onclick = () => {
  lang = lang === 'fa' ? 'en' : 'fa';
  try { localStorage.setItem('lang', lang); } catch {}
  const u = new URL(location.href); if (u.searchParams.has('lang')) { u.searchParams.set('lang', lang); history.replaceState(null, '', u); }
  applyLang();
};
$('load').onclick = loadModel;
$('clear').onclick = async () => {
  try { await caches.delete('shenava-models-v1'); setHint('cleared'); }
  catch { setHint('noCache'); }
};
// Empties the transcript box only: the model, its cache, the meters and the settings are untouched.
$('clearTx').onclick = () => {
  if (session) return;
  $('tx').textContent = '';
  updateButtons();
  setHint('txCleared');
  $('mic').focus({ preventScroll: true }); // the button just disabled itself; keep focus on the page
};
$('mic').onclick = () => { if (session && session.kind === 'mic') session.stopMic(); else if (!session && !needModel()) startMic(); };
$('fileLbl').addEventListener('click', e => { if (!session && needModel()) e.preventDefault(); });
$('file').onchange = async e => {
  const f = e.target.files[0], ctx = speed === 'rt' ? newContext() : null; e.target.value = '';
  if (f) runAudio(await f.arrayBuffer(), ctx); else if (ctx) ctx.close();
};
$('speed').onclick = e => {
  const b = e.target.closest('button'); if (!b) return; speed = b.dataset.v;
  for (const x of $('speed').children) x.setAttribute('aria-pressed', x === b);
};
setInterval(() => { if (session) renderStats(); }, 500);
applyLang();
