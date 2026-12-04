// Streaming feature extractor for Shenava Rizeh v1.5.
// It consumes 16 kHz mono float samples in [-1, 1] and emit 80-dim log-mel frames.

const N_FFT = 512;

// ---- radix-2 FFT (in place, complex) ----
const BITREV = new Uint16Array(N_FFT);
const COS = new Float64Array(N_FFT / 2), SIN = new Float64Array(N_FFT / 2);
for (let i = 0; i < N_FFT; i++) {
  let r = 0;
  for (let b = 0, v = i; b < 9; b++, v >>= 1) r = (r << 1) | (v & 1);
  BITREV[i] = r;
}
for (let i = 0; i < N_FFT / 2; i++) { COS[i] = Math.cos(-2 * Math.PI * i / N_FFT); SIN[i] = Math.sin(-2 * Math.PI * i / N_FFT); }
const RE = new Float64Array(N_FFT), IM = new Float64Array(N_FFT);

// power spectrum of a real frame (length <= 512, zero padded); writes bins 0..nBins-1 into out
function powerSpectrum(frame, out, nBins) {
  RE.fill(0); IM.fill(0);
  for (let i = 0; i < frame.length; i++) RE[BITREV[i]] = frame[i];
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const half = size >> 1, step = N_FFT / size;
    for (let s = 0; s < N_FFT; s += size) {
      for (let j = 0; j < half; j++) {
        const a = s + j, b = a + half, c = COS[j * step], d = SIN[j * step];
        const tr = RE[b] * c - IM[b] * d, ti = RE[b] * d + IM[b] * c;
        RE[b] = RE[a] - tr; IM[b] = IM[a] - ti; RE[a] += tr; IM[a] += ti;
      }
    }
  }
  for (let k = 0; k < nBins; k++) out[k] = RE[k] * RE[k] + IM[k] * IM[k];
}

// growable sample buffer
class Samples {
  constructor() { this.a = new Float32Array(16000 * 30); this.n = 0; }
  push(x) {
    if (this.n + x.length > this.a.length) {
      const b = new Float32Array(Math.max(this.a.length * 2, this.n + x.length)); b.set(this.a.subarray(0, this.n)); this.a = b;
    }
    this.a.set(x, this.n); this.n += x.length;
  }
}

// sparse mel matrix: per mel bin, [startBin, weights...]
function sparseRows(rows) {
  return rows.map(w => {
    let s = 0, e = w.length - 1;
    while (s < w.length && w[s] === 0) s++;
    while (e > s && w[e] === 0) e--;
    return { s, w: Float32Array.from(w.slice(s, e + 1)) };
  });
}

// ---------------------------------------------------------------------------
// Rizeh v1.5: port of tinyasr fbank.rs / fbank_torch.py (kaldi-native-fbank defaults,
// snip_edges=false with mirroring, povey window, pre-emphasis 0.97, 20-7600 Hz, log power).
// Frames come out time-major: Float32Array(80) per frame.
const mel1127 = f => 1127 * Math.log(1 + f / 700);
const RIZEH_WIN = new Float32Array(400);
for (let i = 0; i < 400; i++) RIZEH_WIN[i] = Math.pow(0.5 - 0.5 * Math.cos(2 * Math.PI * i / 399), 0.85);
const RIZEH_MEL = (() => {
  const lo = mel1127(20), hi = mel1127(7600), dl = (hi - lo) / 81, rows = [];
  for (let b = 0; b < 80; b++) {
    const l = lo + b * dl, c = l + dl, r = c + dl, w = new Array(256).fill(0);
    for (let k = 0; k < 256; k++) {
      const m = mel1127(k * 16000 / 512);
      if (l < m && m < r) w[k] = m <= c ? (m - l) / (c - l) : (r - m) / (r - c);
    }
    rows.push(w);
  }
  return sparseRows(rows);
})();
const F32_EPS = 1.1920928955078125e-7;

export class RizehFbank {
  constructor() { this.x = new Samples(); this.t = 0; this.frames = []; this.fr = new Float32Array(400); this.pw = new Float64Array(256); }
  push(samples) { this.x.push(samples); this._run(false); }
  flush() { this._run(true); }
  _frame(t, final) {
    const a = this.x.a, n = this.x.n, fr = this.fr, start = t * 160 + 80 - 200;
    let mean = 0;
    for (let j = 0; j < 400; j++) {
      let i = start + j;
      for (let k = 0; k < 3; k++) { if (i < 0) i = -i - 1; if (final && i >= n) i = 2 * n - 1 - i; }
      fr[j] = a[i]; mean += a[i];
    }
    mean /= 400;
    for (let j = 0; j < 400; j++) fr[j] -= mean;
    for (let j = 399; j > 0; j--) fr[j] = (fr[j] - 0.97 * fr[j - 1]) * RIZEH_WIN[j];
    fr[0] = (fr[0] - 0.97 * fr[0]) * RIZEH_WIN[0];
    powerSpectrum(fr, this.pw, 256);
    const out = new Float32Array(80);
    for (let b = 0; b < 80; b++) {
      const { s, w } = RIZEH_MEL[b]; let acc = 0;
      for (let k = 0; k < w.length; k++) acc += w[k] * this.pw[s + k];
      out[b] = Math.log(Math.max(Math.fround(acc), F32_EPS));
    }
    return out;
  }
  _run(final) {
    const n = this.x.n, total = final ? Math.floor((n + 80) / 160) : Infinity;
    while (this.t < total && (final || this.t * 160 + 280 <= n)) this.frames.push(this._frame(this.t++, final));
  }
}
