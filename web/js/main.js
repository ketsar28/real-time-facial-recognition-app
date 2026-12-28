import * as camera from "./camera.js";
import * as compare from "./compare.js";
import { $, toast } from "./dom.js";
import { listenForFiles } from "./files.js";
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
  for (const name of Object.keys(TITLES)) $(`#view-${name}`).hidden = name !== view;
  for (const link of document.querySelectorAll(".tabs a")) {
    if (link.hash === `#${view}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = TITLES[view];
  if (view === "kamera") camera.show();
  else camera.hide();
  if (!first) {
    scrollTo(0, 0);
    $("#isi").focus({ preventScroll: true });
  }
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
    root.dataset.theme = root.dataset.theme === "gelap" ? "terang" : "gelap";
    try {
      localStorage.setItem("tema", root.dataset.theme);
    } catch {}
    sync();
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
listenForFiles(receiveFiles);
$("#contoh-api").textContent = `curl -F "file=@foto.jpg" ${location.origin}/api/analyze`;
addEventListener("hashchange", route);
route();
loadPeople().catch((e) => toast(e.message));
