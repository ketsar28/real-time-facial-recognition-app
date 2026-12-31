import * as camera from "./camera.js";
import * as compare from "./compare.js";
import { $, toast } from "./dom.js";
import { listenForFiles } from "./files.js";
import { calm, reveal, transition } from "./motion.js";
import { loadPeople } from "./people.js";
import * as photos from "./photos.js";
import * as saved from "./saved.js";
import { whenNear } from "./touch.js";

// Sama dengan PAGES di app/pages.py. Setiap halaman punya alamat sendiri.
const TITLES = {
  kamera: "Kenali Wajah: deteksi wajah, usia, dan ekspresi dari kamera",
  foto: "Baca wajah dari foto: usia, gender, dan ekspresi | Kenali Wajah",
  bandingkan: "Bandingkan dua wajah: apakah orang yang sama? | Kenali Wajah",
  tersimpan: "Wajah tersimpan | Kenali Wajah",
  tentang: "Cara kerja, batas, dan privasi | Kenali Wajah",
};
const pathOf = (name) => (name === "kamera" ? "/" : `/${name}`);
const viewAt = (path) => Object.keys(TITLES).find((name) => pathOf(name) === path);
let view = null;

function route() {
  // Tautan lama memakai #foto dan sejenisnya, jadi tetap diterima lalu dirapikan.
  const old = location.hash.slice(1);
  if (TITLES[old]) history.replaceState(null, "", pathOf(old));
  const next = viewAt(location.pathname) ?? "kamera";
  if (next === view) return;
  const first = view === null;
  view = next;
  if (first) return open();
  transition(open);
  $("#isi").focus({ preventScroll: true });
}

function go(name) {
  if (name !== view) history.pushState(null, "", pathOf(name));
  route();
}

function open() {
  document.body.dataset.view = view;
  for (const name of Object.keys(TITLES)) $(`#view-${name}`).hidden = name !== view;
  for (const link of document.querySelectorAll(".tabs a")) {
    if (link.pathname === pathOf(view)) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  markTab();
  document.title = TITLES[view];
  if (view === "kamera") camera.show();
  else camera.hide();
  scrollTo(0, 0);
}

/** Bingkai kuning di menu berpindah ke halaman yang sedang dibuka. */
function markTab() {
  const link = $('.tabs a[aria-current="page"]');
  const mark = $("#tab-mark");
  mark.style.width = `${link.offsetWidth}px`;
  mark.style.transform = `translateX(${link.offsetLeft}px)`;
}

function themeButton() {
  const root = document.documentElement;
  const button = $("#tema");
  const sync = () => {
    const dark = root.dataset.theme === "gelap";
    button.textContent = dark ? "Mode terang" : "Mode gelap";
    $('meta[name="theme-color"]').content = dark ? "#141617" : "#eeeeea";
  };
  button.addEventListener("click", () => {
    const next = root.dataset.theme === "gelap" ? "terang" : "gelap";
    try {
      localStorage.setItem("tema", next);
    } catch {}
    transition(() => {
      root.dataset.theme = next;
      sync();
    }, "tema");
  });
  sync();
}

function receiveFiles(files, target) {
  if (document.querySelector("dialog[open]")) return;
  if (view === "bandingkan") return compare.receive(files, target);
  if (view === "tersimpan") return saved.addFromPhoto(files[0]);
  go("foto");
  photos.addPhotos(files);
}

camera.setup({
  shot: (file) => {
    go("foto");
    photos.addPhotos([file]);
  },
});
photos.setup();
compare.setup();
saved.setup();
themeButton();
listenForFiles(receiveFiles, (file) => {
  if (document.querySelector("dialog[open]")) return;
  go("tersimpan");
  saved.restore(file);
});
$("#contoh-api").textContent = `curl -F "file=@foto.jpg" ${location.origin}/api/analyze`;
addEventListener("hashchange", route);
addEventListener("popstate", route);
addEventListener("click", (e) => {
  const link = e.target.closest?.("a");
  const name = link?.origin === location.origin && !link.hash && viewAt(link.pathname);
  if (!name || e.defaultPrevented || e.button || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  go(name);
});
route();
reveal();
new ResizeObserver(markTab).observe($(".tabs"));
document.fonts.ready.then(markTab);

// Bilah atas menyatu dengan foto selama halaman belum digulir.
const lift = () => document.body.classList.toggle("scrolled", scrollY > 24);
addEventListener("scroll", lift, { passive: true });
lift();

// Cahaya di area unggah mengikuti kursor atau jari.
if (!calm())
  for (const type of ["pointermove", "pointerdown"])
    addEventListener(type, (e) => {
      const drop = e.target.closest?.(".drop");
      if (!drop) return;
      const area = drop.getBoundingClientRect();
      drop.style.setProperty("--px", `${((e.clientX - area.left) / area.width) * 100}%`);
      drop.style.setProperty("--py", `${((e.clientY - area.top) / area.height) * 100}%`);
    }, { passive: true });
for (const el of document.querySelectorAll("#photo-pick, #photo-sample")) whenNear(el);
addEventListener("touchstart", () => {}, { passive: true }); // Safari baru menampilkan :active setelah ada ini
$("#tahun").textContent = new Date().getFullYear(); // salinan tanpa internet bisa berasal dari tahun lalu
loadPeople().catch((e) => toast(e.message));
navigator.serviceWorker?.register("/sw.js").catch(() => {}); // aplikasinya tetap jalan tanpa ini
