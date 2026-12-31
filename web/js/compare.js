import { analyze } from "./api.js";
import { $, h, openDialog, toast } from "./dom.js";
import { drawFaces, drawSweep, faceThumb, fitCanvas } from "./draw.js";
import { loadImage, pickFiles, preparePhoto } from "./files.js";
import { PAIRS, PORTRAITS, chooseSample, openSamples, shuffled, thumb, whenOnline } from "./gallery.js";
import { decimal, noteText, similarity, verdictOf } from "./format.js";
import { calm, clamp, countUp, ease, loop } from "./motion.js";
import { whenNear } from "./touch.js";

const slots = [null, null];
const names = ["pertama", "kedua"];
let turn = 0;
let busy = 0; // saat pembacaan dimulai, 0 bila tidak sedang membaca
let matched = 0; // saat hasilnya datang

const RESULTS = {
  sama: ["Kemungkinan besar orang yang sama", "Ciri wajah di kedua foto mirip."],
  ragu: ["Belum bisa dipastikan", "Ada kemiripan, tetapi belum cukup. Coba foto yang lebih jelas dan menghadap depan."],
  berbeda: ["Kemungkinan besar orang yang berbeda", "Ciri wajah di kedua foto tidak cukup mirip."],
};

async function put(index, file) {
  try {
    const photo = await preparePhoto(file);
    if (slots[index]) URL.revokeObjectURL(slots[index].url);
    slots[index] = photo;
  } catch (e) {
    return toast(e.message);
  }
  render();
}

function clear(index) {
  URL.revokeObjectURL(slots[index].url);
  slots[index] = null;
  render();
  run();
}

const pick = (index) => pickFiles(false, async ([file]) => (await put(index, file), run()));

/** Foto dari seretan atau tempelan: ke kotak yang dituju, atau ke kotak yang masih kosong. */
export async function receive(files, target) {
  let index = [0, 1].find((i) => target && $(`#slot-${i}`).contains(target));
  for (const file of files.slice(0, 2)) {
    index ??= slots[0] ? 1 : 0;
    await put(index, file);
    index = 1 - index;
  }
  run();
}

function enlarge(index) {
  const act = (fn) => () => {
    dialog.close();
    fn(index);
  };
  const dialog = openDialog({
    title: `Foto ${names[index]}`, wide: true,
    body: h("div", {},
      h("img", { class: "dialog-photo", src: slots[index].url, alt: slots[index].name }),
      h("div", { class: "stage-bar" },
        h("button", { class: "btn", type: "button", onclick: act(pick) }, "Ganti"),
        h("button", { class: "btn", type: "button", onclick: act(clear) }, "Hapus"))),
  });
}

function paint(index, now) {
  const photo = slots[index];
  const root = $(`#slot-${index}`);
  const image = $("img", root);
  const canvas = $("canvas", root);
  if (!photo || !image?.clientWidth) return;
  canvas.style.width = `${image.clientWidth}px`;
  canvas.style.height = `${image.clientHeight}px`;
  const ctx = fitCanvas(canvas);
  if (photo.face && matched)
    drawFaces(ctx, [{ box: photo.face.box, points: photo.face.landmarks, lock: calm() ? 1 : ease((now - matched) / 450) }], {
      scale: image.clientWidth / photo.width,
    });
  else if (busy && !calm()) drawSweep(ctx, image.clientWidth, image.clientHeight, ((now - busy) % 1200) / 1200);
}

/** Garis dari tiap titik wajah di foto pertama ke titik yang sama di foto kedua. */
function link(now) {
  const canvas = $("#cmp-links");
  const ctx = fitCanvas(canvas);
  if (!matched || !slots[0]?.face || !slots[1]?.face) return;
  const frame = canvas.getBoundingClientRect();
  const [from, to] = slots.map((photo, i) => {
    const area = $(`#slot-${i} img`).getBoundingClientRect();
    const scale = area.width / photo.width;
    return photo.face.landmarks.map(([x, y]) => [area.left - frame.left + x * scale, area.top - frame.top + y * scale]);
  });
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "#f7bd2c";
  from.forEach(([x, y], i) => {
    const t = calm() ? 1 : ease((now - matched - 350 - i * 90) / 700);
    if (t <= 0) return;
    const [endX, endY] = to[i];
    const bend = (endX - x) * 0.4;
    // Garis digambar sebagian dengan memotong lengkungnya di titik t.
    const cut = (a, b) => a + (b - a) * t;
    const p1 = [x + bend, y], p2 = [endX - bend, endY];
    const a = [cut(x, p1[0]), cut(y, p1[1])], b = [cut(p1[0], p2[0]), cut(p1[1], p2[1])], c = [cut(p2[0], endX), cut(p2[1], endY)];
    const d = [cut(a[0], b[0]), cut(a[1], b[1])], e = [cut(b[0], c[0]), cut(b[1], c[1])];
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.bezierCurveTo(...a, ...d, cut(d[0], e[0]), cut(d[1], e[1]));
    ctx.stroke();
  });
}

/** Foto dibaca sekali saja, jadi mengganti pilihan wajah tidak perlu bertanya ke server lagi. */
async function read(photo, index) {
  if (photo.faces) return;
  const { faces } = await analyze(photo.blob, { mode: "detect", embedding: true });
  if (!faces.length) throw new Error(`Tidak ada wajah di foto ${names[index]}. Pakai foto yang wajahnya terlihat jelas.`);
  if (faces.length > 1) {
    const image = await loadImage(photo.url);
    for (const face of faces) face.thumb = faceThumb(image, face.box);
  }
  const area = ({ box }) => box.width * box.height;
  photo.faces = faces;
  photo.face = faces.reduce((a, b) => (area(b) > area(a) ? b : a));
}

function renderChoices() {
  slots.forEach((photo, i) => {
    const row = $(`#slot-${i} .pick-row`);
    if (!row) return;
    const faces = photo?.faces?.length > 1 ? photo.faces : [];
    row.hidden = !faces.length;
    row.replaceChildren(...faces.map((face, n) =>
      h("button", { type: "button", "aria-label": `Pakai wajah ${n + 1} di foto ${names[i]}`, "aria-pressed": String(face === photo.face), onclick: () => ((photo.face = face), run()) },
        h("img", { src: face.thumb, alt: "" }))));
  });
}

const animate = loop((now) => {
  if (!$(".versus").clientWidth) return false;
  [0, 1].forEach((i) => paint(i, now));
  link(now);
  return !calm() && Boolean(busy || now - matched < 1600);
});

function render() {
  animate();
  slots.forEach((photo, i) => {
    $(`#slot-${i}`).replaceChildren(
      ...(photo
        ? [
            h("button", { class: "stage stage-photo", type: "button", "aria-label": `Perbesar foto ${names[i]}`, onclick: () => enlarge(i) },
              h("img", { src: photo.url, alt: photo.name, onload: animate }), h("canvas", { "aria-hidden": "true" })),
            h("div", { class: "pick-row", role: "group", "aria-label": `Wajah di foto ${names[i]}`, hidden: true }),
            h("div", { class: "stage-bar" },
              h("button", { class: "btn", type: "button", onclick: () => pick(i) }, "Ganti"),
              h("button", { class: "btn", type: "button", onclick: () => clear(i) }, "Hapus")),
          ]
        : [
            whenNear(h("button", { class: "drop", type: "button", onclick: () => pick(i) }, h("strong", {}, `Foto ${names[i]}`),
              h("span", { class: "by-mouse" }, "Pilih, seret, atau tempel"), h("span", { class: "by-touch" }, "Pilih dari galeri"))),
            h("div", { class: "stage-bar" },
              h("button", { class: "btn", type: "button", onclick: () => chooseSample(async ([file]) => (await put(i, file), run()), PORTRAITS) }, "Pakai contoh")),
          ]),
    );
  });
}

function showProblem(text) {
  $("#cmp-problem").textContent = text;
  $("#cmp-problem").hidden = !text;
}

async function run() {
  const mine = ++turn;
  const result = $("#cmp-result");
  result.replaceChildren();
  showProblem("");
  busy = matched = 0;
  renderChoices();
  animate();
  if (!slots[0] || !slots[1]) return;
  result.replaceChildren(h("p", { class: "verdict" }, "Membandingkan kedua wajah"));
  busy = performance.now();
  animate();
  try {
    await Promise.all(slots.map(read));
    if (mine !== turn) return;
    renderChoices();
    const faces = slots.map((photo) => photo.face);
    const value = similarity(faces[0].embedding, faces[1].embedding);
    busy = 0;
    matched = performance.now();
    animate();
    const [heading, text] = RESULTS[verdictOf(value)];
    const notes = faces.map((face, i) => face.notes.length && `Foto ${names[i]}: ${noteText(face.notes)}`).filter(Boolean);
    const score = Math.max(0, value);
    const place = (value) => `${clamp(value * 100, 3, 97)}%`;
    const marker = h("b", { css: { left: place(score) } });
    result.replaceChildren(
      h("div", { class: "verdict" },
        h("div", { class: "stack" }, h("h2", {}, heading), h("p", {}, [text, ...notes].join(" "))),
        h("div", {},
          h("div", { class: "scale" }, h("i"), h("i"), h("i"),
            marker),
          h("div", { class: "scale-labels" }, h("span", {}, "0, tidak mirip"), h("span", {}, "1, identik")))),
    );
    countUp(score, (value) => {
      marker.style.left = place(value);
      marker.textContent = decimal(value);
    }, 1200);
  } catch (e) {
    if (mine !== turn) return;
    busy = 0;
    animate();
    result.replaceChildren();
    showProblem(e.message);
  }
}

export function setup() {
  render();
  const start = (samples) => openSamples(samples, async (files) => {
    scrollTo({ top: 0, behavior: calm() ? "auto" : "smooth" });
    await put(0, files[0]);
    await put(1, files[1]);
    run();
  });
  $("#cmp-random").addEventListener("click", () => start(shuffled(PORTRAITS, 2)));
  whenOnline(() => $("#cmp-samples").replaceChildren(...PAIRS.map((pair) =>
    whenNear(h("button", { class: "pair", type: "button", onclick: () => start(pair.photos) },
      pair.photos.map((photo) => thumb(photo, 72, 72)), h("span", {}, pair.label))))));
  new ResizeObserver(animate).observe($(".versus"));
}
