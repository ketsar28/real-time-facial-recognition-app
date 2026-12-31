// Tampilan tetap terbuka saat tidak ada internet. Versi terbaru dari server selalu didahulukan,
// dan jawaban /api/ tidak pernah disimpan.
const CACHE = "kenali-wajah-1";
const SHELL = [
  "/", "/foto", "/bandingkan", "/tersimpan", "/tentang", "/css/app.css", "/fonts/hanken-grotesk.woff2", "/img/ikon.svg",
  ...[
    "api.js",
    "backup.js",
    "blur.js",
    "camera.js",
    "cards.js",
    "compare.js",
    "dom.js",
    "draw.js",
    "files.js",
    "format.js",
    "gallery.js",
    "hero.js",
    "main.js",
    "motion.js",
    "people.js",
    "photos.js",
    "sample.js",
    "saved.js",
    "story.js",
    "theme.js",
    "tracker.js",
  ].map((name) => `/js/${name}`),
];

addEventListener("install", (e) => {
  skipWaiting();
  e.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(SHELL)));
});

addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((names) => Promise.all(names.filter((name) => name !== CACHE).map((name) => caches.delete(name))))
      .then(() => clients.claim()),
  );
});

async function fresh(request) {
  try {
    const response = await fetch(request);
    if (response.status === 200) {
      const copy = response.clone();
      caches.open(CACHE).then((cache) => cache.put(request, copy)).catch(() => {});
    }
    return response;
  } catch (e) {
    const saved = await caches.match(request, { ignoreSearch: true });
    if (saved) return saved;
    throw e;
  }
}

addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin || url.pathname.startsWith("/api/")) return;
  e.respondWith(fresh(e.request));
});
