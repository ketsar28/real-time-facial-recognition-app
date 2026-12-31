import * as camera from "./camera.js";
import * as compare from "./compare.js";
import { $, toast } from "./dom.js";
import { listenForFiles } from "./files.js";
import { calm, reveal, transition } from "./motion.js";
import { loadPeople } from "./people.js";
import * as photos from "./photos.js";
import * as saved from "./saved.js";

const TITLES = {
  kamera: "Kenali Wajah: baca wajah langsung dari kamera",
  foto: "Baca wajah dari foto | Kenali Wajah",
  bandingkan: "Bandingkan dua wajah | Kenali Wajah",
  tersimpan: "Wajah tersimpan | Kenali Wajah",
  tentang: "Cara kerja dan privasi | Kenali Wajah",
};
let view = null;

function route() {
  const wanted = location.hash.slice(1);
  if (wanted === "isi") return;
  const next = TITLES[wanted] ? wanted : "kamera";
  if (next === view) return;
  const first = view === null;
  view = next;
  if (first) return open();
  transition(open);
  $("#isi").focus({ preventScroll: true });
}

function open() {
  document.body.dataset.view = view;
  for (const name of Object.keys(TITLES)) $(`#view-${name}`).hidden = name !== view;
  for (const link of document.querySelectorAll(".tabs a")) {
    if (link.hash === `#${view}`) link.setAttribute("aria-current", "page");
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
  location.hash = "foto";
  photos.addPhotos(files);
}

camera.setup({
  shot: (file) => {
    location.hash = "foto";
    photos.addPhotos([file]);
  },
});
photos.setup();
compare.setup();
saved.setup();
themeButton();
listenForFiles(receiveFiles, (file) => {
  if (document.querySelector("dialog[open]")) return;
  location.hash = "tersimpan";
  saved.restore(file);
});
$("#contoh-api").textContent = `curl -F "file=@foto.jpg" ${location.origin}/api/analyze`;
addEventListener("hashchange", route);
route();
reveal();
new ResizeObserver(markTab).observe($(".tabs"));
document.fonts.ready.then(markTab);

// Bilah atas menyatu dengan foto selama halaman belum digulir.
const lift = () => document.body.classList.toggle("scrolled", scrollY > 24);
addEventListener("scroll", lift, { passive: true });
lift();

// Bingkai area unggah sedikit mengikuti penunjuk.
if (!calm() && matchMedia("(hover: hover)").matches)
  addEventListener("pointermove", (e) => {
    const drop = e.target.closest?.(".drop");
    if (!drop) return;
    const area = drop.getBoundingClientRect();
    drop.style.setProperty("--px", `${((e.clientX - area.left) / area.width) * 100}%`);
    drop.style.setProperty("--py", `${((e.clientY - area.top) / area.height) * 100}%`);
  }, { passive: true });
$("#tahun").textContent = new Date().getFullYear();
loadPeople().catch((e) => toast(e.message));
