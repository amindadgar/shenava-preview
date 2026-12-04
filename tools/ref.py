"""Python reference for the web app: streaming decode of Rizeh v1.5 (RNN-T) and Koochik (CTC) with onnxruntime.
usage: ref.py models_dir wav [koochik_first_mode]"""
import sys, math, json, wave, numpy as np, onnxruntime as ort

MD = sys.argv[1]

def read_wav(p):
    import soundfile as sf
    x, sr = sf.read(p, dtype='float32')
    assert sr == 16000
    return x if x.ndim == 1 else x.mean(1)

# ---------------- Rizeh: tinyasr/kaldi fbank (port of fbank_torch.py) -------------
def _mel(f): return 1127.0 * math.log(1 + f / 700.0)
def rizeh_consts():
    i = np.arange(400, dtype=np.float64)
    W = (0.5 - 0.5 * np.cos(2 * math.pi * i / 399)) ** 0.85
    lo, hi = _mel(20.0), _mel(7600.0); dl = (hi - lo) / 81
    M = np.zeros((256, 80))
    for b in range(80):
        l, c, r = lo + b * dl, lo + (b + 1) * dl, lo + (b + 2) * dl
        for k in range(256):
            mm = _mel(k * 16000.0 / 512)
            if l < mm < r: M[k, b] = (mm - l) / (c - l) if mm <= c else (r - mm) / (r - c)
    return W.astype(np.float32), M.astype(np.float32)
RW, RM = rizeh_consts()
def rizeh_fbank(x):
    n = len(x); t = (n + 80) // 160
    start = np.arange(t) * 160 + 80 - 200
    idx = start[:, None] + np.arange(400)[None]
    for _ in range(3):
        idx = np.where(idx < 0, -idx - 1, idx); idx = np.where(idx >= n, 2 * n - 1 - idx, idx)
    w = x[idx].astype(np.float32); w = w - w.mean(1, keepdims=True)
    w = np.concatenate([w[:, :1] - 0.97 * w[:, :1], w[:, 1:] - 0.97 * w[:, :-1]], 1)
    w = w * RW; sp = np.fft.rfft(w, n=512); p = (sp.real ** 2 + sp.imag ** 2)[:, :256].astype(np.float32)
    return np.log(np.maximum(p @ RM, np.finfo(np.float32).eps)).astype(np.float32)

def rizeh_decode(x, enc_name='encoder.int8.onnx', feats_chunks=None):
    d = f'{MD}/rizeh'
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    enc = ort.InferenceSession(f'{d}/{enc_name}', so)
    dec = ort.InferenceSession(f'{d}/decoder.int8.onnx', so); joi = ort.InferenceSession(f'{d}/joiner.int8.onnx', so)
    T, CH = 45, 32
    if feats_chunks is None:
        x = np.concatenate([x, np.zeros(int(0.8 * 16000), np.float32)])
        F = rizeh_fbank(x); n = max(1, (len(F) - T) // CH + 1)
        chunks = [np.pad(F[c*CH:c*CH+T], ((0, max(0, T - len(F[c*CH:c*CH+T]))), (0, 0))) for c in range(n)]
    else:
        chunks = feats_chunks
    states = {i.name: np.zeros([s if isinstance(s, int) else 1 for s in i.shape], np.int64 if 'int64' in i.type else np.float32) for i in enc.get_inputs()[1:]}
    print('  int64 states:', [(i.name, i.shape) for i in enc.get_inputs() if 'int64' in i.type]) if not hasattr(rizeh_decode,'p') else None; rizeh_decode.p=1
    mask = np.full(2080, -1e9, np.float32); mask[np.r_[0:32, 1056:2080]] = 0
    ctx = [0, 0]; toks = []; dout = dec.run(None, {'y': np.array([ctx], np.int64)})[0]
    outn = [q.name for q in enc.get_outputs()[1:]]
    for xc in chunks:
        o = enc.run(None, {'x': xc[None], **states}); eo = o[0][0]
        for name, v in zip(outn, o[1:]): states[name[4:]] = v
        for t in range(len(eo)):
            k = int((joi.run(None, {'encoder_out': eo[t:t+1], 'decoder_out': dout})[0][0] + mask).argmax())
            if k != 0:
                toks.append(k); ctx = [ctx[-1], k]; dout = dec.run(None, {'y': np.array([ctx], np.int64)})[0]
    pieces = [l.rstrip('\n').rsplit(' ', 1)[0] for l in open(f'{d}/tokens.txt', encoding='utf-8')]
    return toks, ''.join(pieces[i] for i in toks).replace('▁', ' ').strip()

# ---------------- Koochik: NeMo mel (center=True reflect, slaney, preemph) -------------
KM = np.array(json.load(open(f'{MD}/koochik/mel_filters_slaney_80x257.json')), np.float32)  # 80x257
i = np.arange(400, dtype=np.float64)
KW = np.zeros(512, np.float32); KW[56:456] = 0.5 - 0.5 * np.cos(2 * math.pi * i / 399)
def koochik_mel(x):
    x = np.concatenate([x[:1], x[1:] - 0.97 * x[:-1]]).astype(np.float32)
    xp = np.pad(x, (256, 256), mode='reflect')
    t = len(x) // 160 + 1
    idx = np.arange(t)[:, None] * 160 + np.arange(512)[None]
    fr = xp[idx] * KW
    sp = np.fft.rfft(fr, n=512); p = (sp.real ** 2 + sp.imag ** 2).astype(np.float32)  # t x 257
    return np.log(p @ KM.T + 5.960464477539063e-08).astype(np.float32).T  # 80 x t

def koochik_decode(x, name='model.int8.onnx', first='zeros'):
    d = f'{MD}/koochik'
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    s = ort.InferenceSession(f'{d}/{name}', so)
    x = np.concatenate([x, np.zeros(int(0.8 * 16000), np.float32)])
    F = koochik_mel(x); n = F.shape[1]
    PRE, CHK = 9, 16
    clc = np.zeros((1, 17, 70, 512), np.float32); clt = np.zeros((1, 17, 512, 8), np.float32); cll = np.zeros(1, np.int64)
    out = []; prev = -1; toks = []
    pos = 0; nout = []
    while pos < n:
        new = F[:, pos:pos+CHK]; L = new.shape[1]
        if pos == 0:
            if first == 'zeros': pre = np.zeros((80, PRE), np.float32)
            elif first == 'log0': pre = np.full((80, PRE), math.log(5.960464477539063e-08), np.float32)
        else:
            pre = F[:, pos-PRE:pos]
        chunk = np.concatenate([pre, new], 1)
        valid = chunk.shape[1]
        chunk = np.pad(chunk, ((0, 0), (0, 25 - valid)))
        o = s.run(None, {'audio_signal': chunk[None], 'length': np.array([valid], np.int64),
                         'cache_last_channel': clc, 'cache_last_time': clt, 'cache_last_channel_len': cll})
        lp, el, clc, clt, cll = o
        nout.append((lp.shape, int(el.reshape(-1)[0])))
        steps = lp[0][:int(el.reshape(-1)[0])] if lp.shape[1] != 1025 else lp[0].T
        for row in lp[0][:int(el.reshape(-1)[0])]:
            k = int(row.argmax())
            if k != prev and k != 1024: toks.append(k)
            prev = k
        pos += CHK
    pieces = [l.rstrip('\n').rsplit(' ', 1)[0] for l in open(f'{d}/tokens.txt', encoding='utf-8')]
    txt = ''.join(pieces[k] for k in toks if not pieces[k].startswith('<')).replace('▁', ' ').strip()
    return nout[:3], toks, txt

if __name__ == '__main__':
    if sys.argv[2] == 'ref5':
        ch = np.fromfile(f'{MD}/rizeh/tract_ref5.chunks.f32', '<f4').reshape(-1, 45, 80)
        exp = [int(v) for v in open(f'{MD}/rizeh/tract_ref5.tokens').read().split()]
        for e in ('encoder.int8.onnx', 'encoder.int4.onnx'):
            t, s = rizeh_decode(None, e, list(ch)); print(e, 'match', t == exp, len(t), len(exp), s)
        sys.exit()
    x = read_wav(sys.argv[2])
    for e in ('encoder.int8.onnx', 'encoder.int4.onnx'):
        print('RIZEH', e, rizeh_decode(x, e)[1])
    for m in ('model.int8.onnx', 'model.int4.onnx'):
        for first in ('zeros', 'log0'):
            sh, t, s = koochik_decode(x, m, first); print('KOOCHIK', m, first, sh, s)
