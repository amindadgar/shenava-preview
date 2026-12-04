# Shenava Rizeh v1.5 · live test

A static web page that runs **Shenava Rizeh v1.5** as a live streaming Persian speech recogniser
inside the browser, on the microphone or any audio file. Nothing is sent to a server: the model downloads once from Hugging Face and stays in the browser's cache, and all audio
is processed on the device that has the page open.

| Precision | Files fetched from `Reza2kn/Shenava-Rizeh-v1.5-sherpa-onnx` | Size |
|---|---|---|
| int8 | `streaming/encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt` | 65 MB |
| int4 | `streaming/encoder.int4.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt` | 44 MB |

The page is in English and Persian: the button in the header switches, the choice is remembered,
and Persian browsers start in Persian. `?lang=fa` or `?lang=en` in the address picks one directly.
All strings are in `i18n.js`.

Pipeline: kaldi fbank (`dsp.js`) → cache-aware Zipformer2 encoder, 320 ms per step → greedy RNN-T
with the English token block masked (`engine.js`). No language model.

## Run on the MacBook

```bash
node serve.mjs
```

Open http://localhost:8787. No `npm install` is needed: onnxruntime-web 1.31.1 is in `vendor/`.

## Phones on the same Wi-Fi

The microphone, the model cache and multi-threading all need HTTPS, so `serve.mjs` also serves
HTTPS on port 8443 with a self-signed certificate (made with `openssl` into `certs/`, and remade
when the Mac's Wi-Fi address changes).

1. Open the `https://<mac-ip>:8443` address that `serve.mjs` prints.
2. Accept the certificate warning once: in Chrome tap **Advanced → Proceed**; in Safari tap
   **Show Details → visit this website**.
3. Allow the microphone when asked.

If macOS asks whether `node` may accept incoming connections, allow it. The certificate's private
key stays in `certs/` and is never served.

## GitHub Pages

The page is plain static files, so GitHub Pages works and gives a real HTTPS link with no
certificate warning. Pages cannot send the COOP/COEP headers that multi-threading needs, so
`coi-sw.js` (a small service worker, registered from `index.html`) adds them in the browser and
reloads the page once on the first visit. Tested with a local server sending no such headers: the
page became cross-origin isolated and ran with 4 threads.

1. The repository root is the site. `certs/` (the local certificate's private key) is in
   `.gitignore` and never committed; `.nojekyll` makes Pages serve the files as they are.
2. In the repository: **Settings → Pages → Build and deployment → Source: Deploy from a branch**,
   then pick branch `main` and folder `/ (root)`.
3. Open `https://<user>.github.io/<repo>/` on any device.

Notes: a GitHub Pages site is public, even from a private repository on most plans. Rizeh is
GPL-3.0, so publishing this page means its source is published under the GPL too (it is: the page
is its own source). `vercel.json` does the same job for Vercel, where no service worker is needed.

## Meters

- **Per chunk / slowest 5% of chunks**: compute time for one 320 ms encoder step, including decoding.
- **Real-time factor**: compute time ÷ audio time. Under 1 keeps up; under 0.5 is comfortable.
- **Behind live**: in real-time modes, how much audio is waiting beyond the one chunk being
  buffered. If it grows, the device cannot keep up.

## Verified

Against a Python onnxruntime reference (`tools/ref.py`; run
`uv run --with onnxruntime --with numpy --with soundfile python tools/ref.py <models dir> <wav>`)
on two FLEURS test clips: int8 transcripts and features match exactly (features to about 3e-6);
int4 differs by one final period. int8 also reproduces the model author's reference tokens (57/57).
On an 8-thread Mac with 4 threads: about 20 ms per 320 ms chunk (real-time factor 0.07).

## Notes

- Inference runs on the page's main thread. onnxruntime-web's multi-threaded build hung during
  setup when started inside a Web Worker (its own proxy worker too), but starts reliably on the
  main thread; 4 threads run the encoder about 2.3× faster than 1. Audio capture runs on the audio
  thread, so it is unaffected.
- Rizeh v1.5: GPL-3.0.
