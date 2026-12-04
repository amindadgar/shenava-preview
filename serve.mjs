// Zero-dependency static server with the cross-origin isolation headers onnxruntime-web needs
// for multi-threading. Serves HTTP on localhost and HTTPS (self-signed) for phones on the LAN.
// usage: node serve.mjs [httpPort=8787] [httpsPort=8443]
import http from 'node:http';
import https from 'node:https';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { networkInterfaces } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const httpPort = +process.argv[2] || 8787, httpsPort = +process.argv[3] || 8443;
const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json', '.wav': 'audio/wav' };
// IPv4 LAN addresses, minus the reserved 240.0.0.0/4 range some virtual interfaces use
const lan = Object.values(networkInterfaces()).flat().filter(i => i && i.family === 'IPv4' && !i.internal && +i.address.split('.')[0] < 224).map(i => i.address);

async function handler(req, res) {
  const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  const file = path.join(root, url.endsWith('/') ? url + 'index.html' : url);
  if (!file.startsWith(root) || file.includes(`${path.sep}certs${path.sep}`)) { res.writeHead(403).end(); return; }
  try {
    const body = await readFile(file);
    res.writeHead(200, {
      'Content-Type': types[path.extname(file)] || 'application/octet-stream',
      'Cache-Control': 'no-cache',
      // NO_COI=1 leaves these out, like GitHub Pages, to exercise coi-sw.js
      ...(process.env.NO_COI ? {} : { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' }),
    });
    res.end(body);
  } catch { res.writeHead(404).end('not found'); }
}

// Self-signed certificate for localhost + this Mac's current LAN addresses. It is regenerated
// when the addresses change (e.g. a new Wi-Fi network), so phones see one warning per new cert.
async function cert() {
  const dir = path.join(root, 'certs'), key = path.join(dir, 'key.pem'), crt = path.join(dir, 'cert.pem'), ips = path.join(dir, 'ips.json');
  const want = ['127.0.0.1', ...lan].sort().join(',');
  const have = existsSync(ips) ? JSON.parse(await readFile(ips, 'utf8')).join(',') : '';
  if (!existsSync(key) || !existsSync(crt) || have !== want) {
    await mkdir(dir, { recursive: true });
    const san = ['DNS:localhost', ...want.split(',').map(ip => 'IP:' + ip)].join(',');
    execFileSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-sha256', '-days', '825',
      '-keyout', key, '-out', crt, '-subj', '/CN=Shenava bench (local)', '-addext', `subjectAltName=${san}`,
      '-addext', 'extendedKeyUsage=serverAuth'], { stdio: 'ignore' });
    await writeFile(ips, JSON.stringify(want.split(',')));
  }
  return { key: await readFile(key), cert: await readFile(crt) };
}

http.createServer(handler).listen(httpPort, '0.0.0.0', () => console.log(`Shenava bench (this Mac): http://localhost:${httpPort}`));
try {
  https.createServer(await cert(), handler).listen(httpsPort, '0.0.0.0', () => {
    console.log(`HTTPS for phones on the same Wi-Fi (accept the certificate warning once):`);
    for (const ip of lan) console.log(`  https://${ip}:${httpsPort}`);
  });
} catch (e) {
  console.log('HTTPS disabled: could not create a certificate with openssl (' + e.message + ')');
}
