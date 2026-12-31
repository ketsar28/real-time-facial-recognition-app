import { analyze } from "./api.js";
import { openBlur } from "./blur.js";
import { faceCard } from "./cards.js";
import { $, askName, h, openDialog, toast } from "./dom.js";
import { drawFaces, drawSweep, faceThumb, fitCanvas } from "./draw.js";
import { download, loadImage, pickFiles, preparePhoto } from "./files.js";
import { ageShort, identity, recognize, saveHint, toCsv } from "./format.js";
import { GROUPS, PORTRAITS, chooseSample, openSamples, shuffled, tiles, whenOnline } from "./gallery.js";
import { calm, clamp, ease, loop } from "./motion.js";
import { addSample, onPeople, people } from "./people.js";
import { byTouch, swipe } from "./touch.js";

const MAX_PHOTOS = 20;
const photos = []; // { name, blob, url, width, height, state, faces, error, image }
let current = null;
let highlighted = null;
let shownPhotos = []; // foto yang tampil di deretan bawah
let only = null; // nama orang yang fotonya sedang disaring
let queue = Promise.resolve();

const image = $("#photo-image");
const overlay = $("#photo-overlay");

const title = (face, i) => face.name ?? `${i + 1}${face.age ? ` · ${ageShort(face.age)}` : ""}`;
const marks = (photo) =>
  (photo.faces ?? []).map((f, i) => ({
    box: f.box, title: title(f, i), emotion: f.emotion.label, dim: highlighted !== null && highlighted !== i,
  }));

function nameFaces(photo) {
  for (const face of photo.faces ?? []) Object.assign(face, identity(recognize(face.embedding, people())));
}

export async function addPhotos(files, { replace = null } = {}) {
  const room = MAX_PHOTOS - photos.length + (replace ? 1 : 0);
  if (files.length > room) toast(`Paling banyak ${MAX_PHOTOS} foto sekaligus. Sisanya dilewati.`);
  let first = null;
  only = null;
  for (const file of files.slice(0, room)) {
    try {
      const photo = { ...(await preparePhoto(file)), state: "antre", faces: null, error: "" };
      const at = replace ? photos.indexOf(replace) : -1;
      if (at >= 0) {
        URL.revokeObjectURL(replace.url);
        photos.splice(at, 1, photo);
        replace = null;
      } else photos.push(photo);
      if (!first) {
        first = photo;
        current = photo;
      }
      queue = queue.then(() => read(photo));
      render();
    } catch (e) {
      toast(e.message);
    }
  }
}

async function read(photo) {
  if (!photos.includes(photo)) return;
  photo.state = "dibaca";
  if (photo === current) render();
  try {
    photo.image = await loadImage(photo.url);
    const result = await analyze(photo.blob, { embedding: true });
    photo.faces = result.faces.map((f) => ({ ...f, thumb: faceThumb(photo.image, f.box) }));
    photo.state = "selesai";
    nameFaces(photo);
    photo.fresh = true;
  } catch (e) {
    photo.state = "gagal";
    photo.error = e.message;
  }
  if (photo === current) render();
  else renderStrip(renderFilter()); // namanya mungkin baru muncul di foto ini
}

function remove(photo) {
  const at = photos.indexOf(photo);
  photos.splice(at, 1);
  URL.revokeObjectURL(photo.url);
  current = photos[Math.min(at, photos.length - 1)] ?? null;
  render();
}

// Sapuan berjalan selama foto dibaca, lalu bingkainya mengunci satu per satu.
const STAGGER = 90;
const LOCK = 420;
let lockedAt = 0;
let sweepAt = 0;
const animate = loop((now) => {
  paint(now);
  if (!current || calm()) return false;
  if (current.state === "antre" || current.state === "dibaca") return true;
  return now - lockedAt < LOCK + STAGGER * (current.faces?.length ?? 0);
});

function paint(now = performance.now()) {
  if (!current || !image.clientWidth) return;
  overlay.style.width = `${image.clientWidth}px`;
  overlay.style.height = `${image.clientHeight}px`;
  const ctx = fitCanvas(overlay);
  const faces = marks(current).map((mark, i) => ({
    ...mark, lock: calm() ? 1 : ease((now - lockedAt - i * STAGGER) / LOCK),
  }));
  drawFaces(ctx, faces, {
    scale: image.clientWidth / current.width, font: Math.max(12, Math.min(17, image.clientWidth / 56)),
  });
  if (!calm() && (current.state === "antre" || current.state === "dibaca"))
    drawSweep(ctx, image.clientWidth, image.clientHeight, ((now - sweepAt) % 1500) / 1500);
}

/** Nama yang dikenali di semua foto, beserta jumlah fotonya. */
function peopleInPhotos() {
  const count = new Map();
  for (const photo of photos)
    for (const name of new Set((photo.faces ?? []).map((f) => f.name).filter(Boolean))) count.set(name, (count.get(name) ?? 0) + 1);
  return [...count].sort((a, b) => a[0].localeCompare(b[0], "id"));
}

function renderFilter() {
  const found = photos.length > 1 ? peopleInPhotos() : [];
  if (!found.some(([name]) => name === only)) only = null;
  const option = (name, label) =>
    h("button", { class: "btn btn-small", type: "button", "aria-pressed": String(name === only), onclick: () => ((only = name), render()) }, label);
  $("#photo-people").hidden = !found.length;
  $("#photo-people").replaceChildren(...(found.length ? [option(null, "Semua foto"), ...found.map(([name, n]) => option(name, `${name}, ${n} foto`))] : []));
  const shown = only ? photos.filter((p) => p.faces?.some((f) => f.name === only)) : photos;
  if (current && !shown.includes(current)) current = shown[0];
  shownPhotos = shown;
  return shown;
}

function renderStrip(shown) {
  const strip = shown.map((photo) =>
    h("li", {}, h(
      "button",
      { type: "button", "aria-label": `Lihat ${photo.name}`, "aria-current": photo === current ? "true" : null, onclick: () => ((current = photo), render()) },
      h("img", { src: photo.url, alt: "" }),
    )),
  );
  const add = (label, onclick) => strip.push(h("li", {}, h("button", { type: "button", class: "add", onclick }, label)));
  if (photos.length < MAX_PHOTOS) {
    add("Tambah foto", () => pickFiles(true, addPhotos));
    add("Foto contoh", () => chooseSample(addPhotos));
  }
  const row = $("#photo-strip");
  row.replaceChildren(...strip);
  const at = $("[aria-current]", row);
  if (at) row.scrollLeft = clamp(row.scrollLeft, at.offsetLeft + at.offsetWidth - row.clientWidth, at.offsetLeft);
}

/** Terangkan satu wajah di foto dan redupkan yang lain. `null` untuk menerangkan semuanya. */
function highlight(index) {
  if (index === highlighted) return;
  highlighted = index;
  [...$("#photo-faces").children].forEach((card, i) => card.classList.toggle("on", i === index));
  paint();
}

/** Tanpa kursor, wajah yang diterangkan mengikuti kartu yang sedang dibaca di bawah foto. */
const follow = loop(() => {
  const list = $("#photo-faces");
  if (!list.clientHeight) return false;
  // Di HP miring daftarnya bergulir sendiri. Tingginya saja tidak cukup jadi tanda, karena kartu yang sedang naik menambahnya.
  const inside = getComputedStyle(list).maxHeight === "none" ? 0 : list.scrollHeight - list.clientHeight;
  const area = list.getBoundingClientRect();
  const stage = $("#photo-stage").getBoundingClientRect();
  const line = inside > 1 ? area.top + (area.height * list.scrollTop) / inside : stage.bottom + 72;
  const moved = inside > 1 ? list.scrollTop > 0 : scrollY > 0;
  const index = moved ? [...list.children].findLastIndex((card) => card.getBoundingClientRect().top < line) : -1;
  highlight(index < 0 ? null : index);
  return false;
});

/** Pindah ke foto di sebelahnya, dengan foto baru masuk dari arah geseran. */
function step(by) {
  const next = shownPhotos[shownPhotos.indexOf(current) + by];
  if (!next) return;
  current = next;
  render();
  if (calm()) return;
  for (const layer of [image, overlay])
    layer.animate([{ opacity: 0, translate: `${by * 90}px 0` }, { opacity: 1, translate: "0 0" }], { duration: 320, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)" });
}

function render() {
  highlighted = null;
  const shown = renderFilter();
  const fresh = Boolean(current?.fresh);
  if (current) current.fresh = false;
  if (fresh) lockedAt = performance.now();
  $("#photo-empty").hidden = Boolean(current);
  $("#photo-work").hidden = !current;
  if (!current) return;
  if (image.src !== current.url) image.src = current.url;
  image.alt = current.name;

  const { state, faces, error } = current;
  const working = state === "antre" || state === "dibaca";
  const status = $("#photo-status");
  status.hidden = !working;
  status.textContent = "Membaca foto";
  $("#photo-count").textContent = working
    ? "Membaca foto"
    : state === "gagal" ? "Foto ini belum terbaca" : faces.length ? `${faces.length} wajah ditemukan` : "Tidak ada wajah yang ditemukan";
  const problem = $("#photo-problem");
  problem.textContent = error || (faces?.length === 0 ? "Coba foto yang lebih terang, dengan wajah menghadap depan dan tidak terlalu kecil." : "");
  problem.hidden = !problem.textContent;
  $("#photo-save").disabled = $("#photo-blur").disabled = $("#photo-csv").disabled = !faces?.length;

  $("#photo-faces").replaceChildren(
    ...(faces ?? []).map((face, i) =>
      faceCard(face, {
        number: i + 1,
        enter: fresh ? i : undefined,
        onsave: () => save(face),
        onhover: (on) => highlight(on ? i : null),
      }),
    ),
  );
  renderStrip(shown);
  if (working && !sweepAt) sweepAt = performance.now();
  if (!working) sweepAt = 0;
  animate();
  if (byTouch.matches) follow(); // kartunya baru dibuat ulang
}

async function save(face) {
  const name = await askName({
    title: "Simpan nama wajah ini", preview: face.thumb, names: people().map((p) => p.name),
    hint: saveHint(face.notes),
  });
  if (!name) return;
  try {
    const { added } = await addSample(name, face.embedding, face.thumb);
    toast(added ? `Contoh wajah ${name} ditambahkan.` : `${name} tersimpan dan akan dikenali mulai sekarang.`);
  } catch (e) {
    toast(e.message);
  }
}

function annotated(photo) {
  const canvas = h("canvas", { width: photo.width, height: photo.height });
  const ctx = canvas.getContext("2d");
  ctx.drawImage(photo.image, 0, 0);
  drawFaces(ctx, marks(photo), { font: Math.max(14, photo.width / 70) });
  return canvas;
}

const baseName = (photo) => photo.name.replace(/\.[^.]+$/, "");

function saveImage(photo) {
  annotated(photo).toBlob((blob) => download(blob, `${baseName(photo)}-hasil.png`), "image/png");
}

function saveCsv() {
  const rows = [["foto", "wajah", "nama", "mungkin", "kemiripan", "usia", "keyakinan_usia", "gender", "keyakinan_gender", "ekspresi", "keyakinan_ekspresi", "x", "y", "lebar", "tinggi"]];
  for (const photo of photos)
    (photo.faces ?? []).forEach((f, i) =>
      rows.push([
        photo.name, i + 1, f.name, f.guess, f.score?.toFixed(3), f.age.label === "70+" ? "70 ke atas" : f.age.label.replace("-", " sampai "), f.age.confidence,
        f.gender.label, f.gender.confidence, f.emotion.label, f.emotion.confidence,
        ...["x", "y", "width", "height"].map((k) => Math.round(f.box[k])),
      ]),
    );
  download(new Blob([toCsv(rows)], { type: "text/csv" }), "hasil-wajah.csv");
}

function enlarge() {
  const photo = current;
  const picture = photo.faces?.length ? annotated(photo) : h("img", { src: photo.url, alt: photo.name });
  picture.classList.add("dialog-photo");
  const act = (fn) => () => {
    dialog.close();
    fn();
  };
  const dialog = openDialog({
    title: photo.name, wide: true,
    body: h("div", {}, picture, h(
      "div",
      { class: "stage-bar" },
      h("button", { class: "btn", type: "button", onclick: act(replaceCurrent) }, "Ganti"),
      h("button", { class: "btn", type: "button", onclick: act(() => remove(photo)) }, "Hapus"),
    )),
  });
}

function replaceCurrent() {
  const photo = current;
  pickFiles(false, (files) => addPhotos(files, { replace: photo }));
}

export function setup() {
  $("#photo-pick").addEventListener("click", () => pickFiles(true, addPhotos));
  const start = (samples) => openSamples(samples, (files) => {
    scrollTo(0, 0); // galerinya di bawah, sedangkan hasilnya muncul di atas
    return addPhotos(files);
  });
  $("#photo-sample").addEventListener("click", () => start([{ file: "contoh-kelompok.jpg" }]));
  $("#photo-random").addEventListener("click", () => start(shuffled(PORTRAITS, 4)));
  whenOnline(() => $("#photo-gallery").replaceChildren(...tiles([...GROUPS, ...PORTRAITS], (sample) => start([sample]))));
  const stage = $("#photo-stage");
  stage.addEventListener("click", enlarge);
  swipe(stage, {
    move: (far) => shownPhotos.length > 1 && stage.style.setProperty("--drag", `${far}px`),
    end: (by) => {
      stage.style.removeProperty("--drag");
      if (by) step(by);
    },
  });
  if (byTouch.matches) addEventListener("scroll", follow, { passive: true, capture: true }); // termasuk gulir di dalam daftar
  $("#photo-replace").addEventListener("click", replaceCurrent);
  $("#photo-remove").addEventListener("click", () => remove(current));
  $("#photo-save").addEventListener("click", () => saveImage(current));
  $("#photo-blur").addEventListener("click", () => openBlur(current));
  $("#photo-csv").addEventListener("click", saveCsv);
  image.addEventListener("load", animate);
  new ResizeObserver(() => paint()).observe(image);
  onPeople(() => {
    photos.forEach(nameFaces);
    if (current) render();
  });
}
