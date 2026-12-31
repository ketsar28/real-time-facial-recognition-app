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
    "touch.js",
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

const pause = (ms) => new Promise((done) => setTimeout(done, ms));

// Saat internet kembali, browser melapor "online" sedikit lebih awal daripada jaringannya. Berkas
// yang belum punya salinan karena itu dicoba lagi, supaya fotonya tidak tampil rusak.
async function fresh(request, retries = 3) {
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
    if (!retries || request.mode === "navigate") throw e;
    await pause(700);
    return fresh(request, retries - 1);
  }
}

addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin || url.pathname.startsWith("/api/")) return;
  e.respondWith(fresh(e.request));
});
