import { analyze } from "./api.js";
import { faceCard, moodBar, moodTable } from "./cards.js";
import { $, askName, h, openDialog, toast } from "./dom.js";
import { drawFaces, drawSweep, faceThumb, fitCanvas } from "./draw.js";
import { canvasBlob, download } from "./files.js";
import { EMOTIONS, ageShort, durationText, percent, recognize, saveHint, toCsv } from "./format.js";
import * as hero from "./hero.js";
import { calm, clamp, ease, loop, transition } from "./motion.js";
import { addSample, people } from "./people.js";
import * as story from "./story.js";
import { EmotionLog, Tracker } from "./tracker.js";

const SEND_WIDTH = 640;
const FULL_EVERY = 600; // jeda minimal antar pembacaan usia, gender, dan ekspresi
const MIN_GAP = 70;

const stage = $("#cam-stage");
const video = $("#cam-video");
const overlay = $("#cam-overlay");
const status = $("#cam-status");
const problem = $("#cam-problem");
const list = $("#cam-faces");

const tracker = new Tracker();
const log = new EmotionLog(60);
const opened = new Set();
const moods = new Map(); // ekspresi yang terakhir tampil di kartu, supaya batangnya bergeser halus

let stream = null;
let session = 0; // naik setiap kamera dinyalakan atau dimatikan, supaya putaran lama berhenti
let aborter = null;
let facing = "user";
let device = null; // kamera tertentu, dipakai bila kameranya tidak punya keterangan depan atau belakang
let visible = false;
let lastFull = 0;
let speed = 0;
let pressing = false;
let onShot = () => {};
let recap = null; // ringkasan sesi terakhir

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const mirrored = () => video.classList.contains("mirror");

const CAMERA_PROBLEMS = {
  NotAllowedError: "Izin kamera ditolak. Buka pengaturan situs di bilah alamat browser, izinkan kamera, lalu coba lagi.",
  NotFoundError: "Kamera tidak ditemukan. Sambungkan kamera, atau pakai foto.",
  NotReadableError: "Kamera sedang dipakai aplikasi lain. Tutup aplikasi itu, lalu coba lagi.",
  OverconstrainedError: "Kamera ini tidak mendukung ukuran gambar yang diminta. Coba kamera lain.",
};

function showProblem(text) {
  problem.textContent = text;
  problem.hidden = !text;
}

async function start() {
  showProblem("");
  if (!navigator.mediaDevices?.getUserMedia)
    return showProblem("Browser hanya mengizinkan kamera di alamat https atau localhost. Untuk sekarang, pakai foto.");
  const mine = ++session;
  const button = $("#cam-start");
  button.disabled = true;
  button.textContent = "Menunggu izin kamera";
  try {
    const media = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { ...(device ? { deviceId: { exact: device } } : { facingMode: facing }), width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    if (mine !== session) return media.getTracks().forEach((t) => t.stop());
    stream = media;
    const track = media.getVideoTracks()[0];
    track.addEventListener("ended", () => {
      if (stream !== media) return;
      stop();
      showProblem("Kamera terputus. Sambungkan lagi, lalu nyalakan kembali.");
    });
    video.srcObject = media;
    video.classList.toggle("mirror", (track.getSettings().facingMode ?? "user") !== "environment");
    await video.play();
    if (mine !== session) return;
    scrollTo(0, 0);
    transition(() => mine === session && setLive(true), "kamera");
    const cameras = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    $("#cam-flip").hidden = cameras.length < 2;
    run(mine);
  } catch (e) {
    if (mine !== session) return;
    device = null;
    stop();
    showProblem(CAMERA_PROBLEMS[e.name] ?? "Kamera gagal dinyalakan. Muat ulang halaman, lalu coba lagi.");
  } finally {
    button.disabled = false;
    button.textContent = "Nyalakan kamera";
  }
}

/** HP bertukar antara kamera depan dan belakang. Laptop berpindah ke webcam berikutnya. */
async function flip() {
  const now = stream?.getVideoTracks()[0].getSettings();
  if (!now) return;
  if (now.facingMode) facing = now.facingMode === "user" ? "environment" : "user";
  else {
    const cameras = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    device = cameras[(cameras.findIndex((c) => c.deviceId === now.deviceId) + 1) % cameras.length].deviceId;
  }
  stop();
  start();
}

export function stop() {
  session++;
  if (stream) recap = log.report() ?? recap;
  $("#cam-recap").hidden = !recap;
  aborter?.abort();
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  if (document.fullscreenElement) document.exitFullscreen();
  setLive(false);
}

function setLive(live) {
  for (const id of ["#cam-work", "#cam-video", "#cam-bar", "#cam-timeline", "#cam-status"]) $(id).hidden = !live;
  for (const id of ["#cam-hero", "#cam-story", "#cam-end"]) $(id).hidden = live;
  document.body.classList.toggle("live", live);
  tracker.reset();
  opened.clear();
  born.clear();
  moods.clear();
  started = 0;
  scenes();
  paint();
  lastFull = speed = 0;
  if (live) log.reset();
  status.textContent = "Menghubungi server";
  renderFaces();
  renderTimeline();
}

async function snap(mine, options) {
  const scale = Math.min(1, SEND_WIDTH / video.videoWidth);
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  const blob = await canvasBlob(canvas, 0.82);
  const { faces } = await analyze(blob, { ...options, signal: aborter.signal });
  for (const face of faces) {
    for (const key of Object.keys(face.box)) face.box[key] /= scale;
    face.landmarks = face.landmarks.map(([x, y]) => [x / scale, y / scale]);
  }
  return mine === session ? faces : null;
}

/** Ulangi `step` selama kamera menyala. Saat gagal, jeda antar percobaan makin panjang. */
async function repeat(mine, step) {
  let failures = 0;
  while (mine === session) {
    if (document.hidden || video.readyState < 2) {
      await wait(200);
      continue;
    }
    try {
      await step();
      failures = 0;
    } catch (e) {
      if (mine !== session || e.name === "AbortError") return;
      failures++;
      status.textContent = e.status === 503 ? "Server ramai, mencoba lagi" : "Koneksi terganggu, mencoba lagi";
      await wait(Math.min(8000, 800 * 2 ** (failures - 1)));
    }
  }
}

// Dua putaran berjalan berdampingan. Yang pertama hanya mencari letak wajah supaya bingkai
// mengikuti gerakan, yang kedua membaca usia, gender, ekspresi, dan nama dengan lebih pelan.
function run(mine) {
  aborter = new AbortController();
  repeat(mine, async () => {
    const started = performance.now();
    const faces = await snap(mine, { mode: "detect" });
    if (!faces) return;
    const now = performance.now();
    tracker.update(faces, started);
    const rate = 1000 / (now - started);
    speed = speed ? speed * 0.8 + rate * 0.2 : rate;
    const shown = tracker.visible();
    status.textContent = `${shown.length} wajah, ${speed.toFixed(0)} kali per detik`;
    if (shown.length !== list.childElementCount) renderFaces();
    if (log.add(tracker.largest()?.emotion?.label ?? null, now, shown.length)) renderTimeline();
    await wait(Math.max(0, MIN_GAP - (now - started)));
  });
  repeat(mine, async () => {
    const waiting = tracker.visible().some((t) => !t.emotion);
    if (!tracker.visible().length || (!waiting && performance.now() - lastFull < FULL_EVERY)) return wait(60);
    const known = people();
    const before = tracker.snapshot();
    const faces = await snap(mine, { mode: "full", embedding: known.length > 0 });
    if (!faces) return;
    for (const face of faces) face.match = recognize(face.embedding, known);
    tracker.describe(faces, before);
    lastFull = performance.now();
    renderFaces();
  });
}

function renderFaces() {
  if (pressing) return; // kartu yang sedang ditekan jangan diganti dulu, nanti kliknya hilang
  const focused = list.contains(document.activeElement) ? document.activeElement : null;
  const place = focused && { face: focused.closest(".face").dataset.face, tag: focused.localName };
  const tracks = tracker.visible();
  $("#cam-count").textContent = tracks.length ? `${tracks.length} wajah di kamera` : "Belum ada wajah di kamera";
  list.replaceChildren(
    ...tracks.map((track) =>
      faceCard(track, {
        number: track.id,
        enter: moods.has(track.id) ? undefined : 0,
        from: moods.get(track.id),
        open: opened.has(track.id),
        ontoggle: (open) => (open ? opened.add(track.id) : opened.delete(track.id)),
        onsave: () => save(track),
      }),
    ),
  );
  for (const track of tracks) moods.set(track.id, track.emotion?.scores ?? null);
  // Kembalikan fokus keyboard ke tombol yang sama di kartu yang baru.
  const card = place && $(`[data-face="${place.face}"]`, list);
  if (card) ($(place.tag, card) ?? $("summary", card))?.focus({ preventScroll: true });
}

async function save(track) {
  // Ambil gambar sekarang juga, sebelum orangnya bergerak saat nama diketik.
  const shot = document.createElement("canvas");
  shot.width = video.videoWidth;
  shot.height = video.videoHeight;
  shot.getContext("2d").drawImage(video, 0, 0);
  try {
    const { faces } = await analyze(await canvasBlob(shot, 0.92), { mode: "detect", embedding: true });
    const center = (b) => [b.x + b.width / 2, b.y + b.height / 2];
    const [cx, cy] = center(track.target);
    const distance = (f) => Math.hypot(center(f.box)[0] - cx, center(f.box)[1] - cy);
    const face = faces.sort((a, b) => distance(a) - distance(b))[0];
    if (!face || distance(face) > track.target.width) return toast("Wajahnya keluar dari kamera. Coba lagi.");
    const thumb = faceThumb(shot, face.box);
    const name = await askName({
      title: "Simpan nama wajah ini", preview: thumb, names: people().map((p) => p.name),
      hint: saveHint(face.notes),
    });
    if (!name) return;
    const { added } = await addSample(name, face.embedding, thumb);
    lastFull = 0;
    toast(added ? `Contoh wajah ${name} ditambahkan.` : `${name} tersimpan dan akan dikenali mulai sekarang.`);
  } catch (e) {
    toast(e.message);
  }
}

const ticks = Array.from({ length: 60 }, () => h("i"));
$("#cam-ticks").append(...ticks);
$("#cam-legend").append(
  ...Object.values(EMOTIONS).map((e) => h("li", {}, h("i", { class: "swatch", css: { "background-color": e.color } }), e.label)),
);

function renderTimeline() {
  const offset = ticks.length - log.ticks.length;
  ticks.forEach((tick, i) => {
    const label = log.ticks[i - offset];
    tick.classList.toggle("on", Boolean(label));
    tick.style.backgroundColor = label ? EMOTIONS[label].color : "";
    tick.classList.toggle("new", Boolean(label) && i === ticks.length - 1);
  });
  const summary = log.summary();
  $("#cam-summary").textContent = summary
    ? `Paling sering ${EMOTIONS[summary.label].label.toLowerCase()}, ${percent(summary.share)} dari waktu wajah terlihat.`
    : "Mulai terisi begitu ada wajah.";
}

function trackTitle(track) {
  if (track.name) return track.name;
  return track.age ? `${track.id} · ${ageShort(track.age)}` : `${track.id}`;
}

const born = new Map(); // kapan tiap wajah pertama terlihat, untuk bingkai yang mengunci
let started = 0;
let lastPaint = 0;
const paint = loop((now) => {
  if (!visible || !stream) return false;
  const elapsed = Math.min(100, now - lastPaint);
  lastPaint = now;
  const { videoWidth, videoHeight } = video;
  if (!videoWidth || !video.clientWidth) return;
  // Gambar bisa lebih kecil dari bingkainya, jadi kanvas mengikuti letak gambar sebenarnya.
  const scale = Math.min(video.clientWidth / videoWidth, video.clientHeight / videoHeight);
  const width = videoWidth * scale;
  const height = videoHeight * scale;
  overlay.style.width = `${width}px`;
  overlay.style.height = `${height}px`;
  const ctx = fitCanvas(overlay);
  tracker.animate(elapsed, performance.now());
  const faces = tracker.visible().map((track) => {
    if (!born.has(track.id)) born.set(track.id, now);
    const { box, points } = track;
    return {
      box, title: trackTitle(track), emotion: track.emotion?.label,
      lock: calm() ? 1 : ease((now - born.get(track.id)) / 420),
      points: points?.map(([x, y]) => [box.x + x * box.width, box.y + y * box.height]),
    };
  });
  drawFaces(ctx, faces, { scale, font: clamp(width / 52, 12, 18), mirror: mirrored() ? videoWidth : 0 });
  started ||= now;
  if (!calm() && now - started < 1300) drawSweep(ctx, width, height, (now - started) / 1300);
});

function showRecap() {
  const { seconds, most, shares, history } = recap;
  const rows = [["detik", "jumlah_wajah", "ekspresi_wajah_terbesar"], ...history];
  openDialog({
    title: "Ringkasan sesi kamera",
    body: h("div", { class: "stack" },
      h("p", {}, `Kamera menyala ${durationText(seconds)}, paling banyak ${most} wajah sekaligus.`),
      moodBar(shares),
      moodTable(shares),
      h("p", { class: "hint" }, "Dihitung setiap detik dari wajah terbesar. Ekspresi yang terbaca bukan ukuran perasaan. Nama tidak ikut dicatat."),
      h("div", { class: "row" }, h("button", { class: "btn btn-main", type: "button", onclick: () => download(new Blob([toCsv(rows)], { type: "text/csv" }), "sesi-kamera.csv") }, "Unduh CSV"))),
  });
}

async function shoot() {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  const time = new Date().toLocaleTimeString("id-ID", { hour12: false }).replaceAll(/\D/g, "");
  onShot(new File([await canvasBlob(canvas, 0.94)], `kamera-${time}.jpg`, { type: "image/jpeg" }));
}

/** Adegan beranda hanya bergerak selama beranda terlihat dan kamera mati. */
function scenes() {
  hero.play(visible && !stream);
  story.play(visible && !stream);
}

export function setup({ shot }) {
  onShot = shot;
  hero.setup();
  story.setup();
  $("#cam-start-end").addEventListener("click", () => {
    scrollTo({ top: 0, behavior: calm() ? "auto" : "smooth" });
    start();
  });
  list.addEventListener("pointerdown", () => (pressing = true));
  for (const type of ["pointerup", "pointercancel"]) addEventListener(type, () => setTimeout(() => (pressing = false)));
  $("#cam-start").addEventListener("click", start);
  $("#cam-stop").addEventListener("click", () => transition(stop, "kamera"));
  $("#cam-recap").addEventListener("click", showRecap);
  $("#cam-shot").addEventListener("click", () => shoot().catch((e) => toast(e.message)));
  $("#cam-flip").addEventListener("click", () => flip().catch((e) => toast(e.message)));
  const full = $("#cam-full");
  full.hidden = !document.fullscreenEnabled;
  full.addEventListener("click", () => stage.requestFullscreen().catch(() => toast("Layar penuh tidak tersedia di sini.")));
}

export function show() {
  if (visible) return;
  visible = true;
  lastPaint = performance.now();
  scenes();
}

export function hide() {
  visible = false;
  scenes();
  if (stream) stop();
  else session++;
}
