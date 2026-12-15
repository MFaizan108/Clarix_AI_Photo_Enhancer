const SHELL_CACHE = 'clarix-shell-v11';
const SHELL_ASSETS = [
  './',
  './index.html',
  './style.css',
  './app.js',
  './ai-engine.js',
  './ai-worker.js',
  './filters.js',
  './samples.js',
  './manifest.json',
  './assets/favicon.svg',
  './assets/icon-192.png',
  './assets/icon-512.png'
];

/**
 * Attach COOP + COEP (credentialless) headers to same-origin responses so static hosts
 * like GitHub Pages gain `crossOriginIsolated === true` (unlocking SharedArrayBuffer and
 * 4x-6x faster multi-threaded ONNX WASM inference without breaking CDN fonts or models).
 */
function withIsolationHeaders(response) {
  if (!response || response.status === 0 || response.type === 'opaque') {
    return response;
  }
  const headers = new Headers(response.headers);
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
  headers.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers
  });
}

self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'SKIP_WAITING') {
    self.skipWaiting();
  }
});

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(SHELL_CACHE).then((cache) => cache.addAll(SHELL_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((key) => key.startsWith('clarix-shell-') && key !== SHELL_CACHE)
          .map((key) => caches.delete(key))
      )
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;

  const url = new URL(request.url);
  // Let large ONNX models & external CDN requests bypass the shell SW cache (handled by Cache API in ai-engine.js)
  if (url.pathname.endsWith('.onnx') || url.origin !== self.location.origin) {
    return;
  }

  event.respondWith(
    caches.match(request).then((cached) => {
      const networkFetch = fetch(request)
        .then((response) => {
          if (response && response.ok && response.type === 'basic') {
            const clone = response.clone();
            caches.open(SHELL_CACHE).then((cache) => cache.put(request, clone));
          }
          return withIsolationHeaders(response);
        })
        .catch(() => (cached ? withIsolationHeaders(cached) : undefined));

      return cached ? withIsolationHeaders(cached) : networkFetch;
    })
  );
});
