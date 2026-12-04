// Service worker that makes the page cross-origin isolated on hosts that cannot send custom
// headers (e.g. GitHub Pages). onnxruntime-web needs isolation (SharedArrayBuffer) to use more than
// one CPU thread. It re-serves this site's own responses with COOP/COEP added; requests to other
// sites (Hugging Face, Google Fonts) are left to the browser and already use CORS.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));

self.addEventListener('fetch', e => {
  const req = e.request;
  if (new URL(req.url).origin !== self.location.origin) return;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  e.respondWith(fetch(req).then(res => {
    if (res.status === 0 || res.type === 'opaqueredirect') return res;
    const headers = new Headers(res.headers);
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
  }));
});
