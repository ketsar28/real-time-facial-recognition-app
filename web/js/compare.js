import { compare } from "./api.js";
import { $, h, openDialog, toast } from "./dom.js";
import { drawFaces, fitCanvas } from "./draw.js";
import { fetchSample, pickFiles, preparePhoto } from "./files.js";
import { noteText } from "./format.js";

const slots = [null, null];
const names = ["pertama", "kedua"];
let turn = 0;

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
  slots.forEach((s) => s && (s.face = null));
  render();
}

function clear(index) {
  URL.revokeObjectURL(slots[index].url);
  slots[index] = null;
  slots.forEach((s) => s && (s.face = null));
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

function paint(index) {
  const photo = slots[index];
  const root = $(`#slot-${index}`);
  const image = $("img", root);
  const canvas = $("canvas", root);
  if (!photo?.face || !image?.clientWidth) return;
  canvas.style.width = `${image.clientWidth}px`;
  canvas.style.height = `${image.clientHeight}px`;
  drawFaces(fitCanvas(canvas), [{ box: photo.face.box }], { scale: image.clientWidth / photo.width });
}

function render() {
  slots.forEach((photo, i) => {
    $(`#slot-${i}`).replaceChildren(
      ...(photo
        ? [
            h("button", { class: "stage stage-photo", type: "button", "aria-label": `Perbesar foto ${names[i]}`, onclick: () => enlarge(i) },
              h("img", { src: photo.url, alt: photo.name, onload: () => paint(i) }), h("canvas", { "aria-hidden": "true" })),
            h("div", { class: "stage-bar" },
              h("button", { class: "btn", type: "button", onclick: () => pick(i) }, "Ganti"),
              h("button", { class: "btn", type: "button", onclick: () => clear(i) }, "Hapus")),
          ]
        : [h("button", { class: "drop", type: "button", onclick: () => pick(i) }, h("strong", {}, `Foto ${names[i]}`), h("span", {}, "Pilih, seret, atau tempel"))]),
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
  if (!slots[0] || !slots[1]) return;
  result.replaceChildren(h("p", { class: "verdict" }, "Membandingkan kedua wajah"));
  try {
    const data = await compare(slots[0].blob, slots[1].blob);
    if (mine !== turn) return;
    [data.first, data.second].forEach((side, i) => {
      slots[i].face = side.face;
      paint(i);
    });
    const [heading, text] = RESULTS[data.verdict];
    const notes = [data.first, data.second].map((s, i) => s.face.notes.length && `Foto ${names[i]}: ${noteText(s.face.notes)}`).filter(Boolean);
    const score = Math.max(0, data.similarity);
    result.replaceChildren(
      h("div", { class: "verdict" },
        h("div", { class: "stack" }, h("h2", {}, heading), h("p", {}, [text, ...notes].join(" "))),
        h("div", {},
          h("div", { class: "scale" }, h("i"), h("i"), h("i"),
            h("b", { css: { left: `${Math.min(97, Math.max(3, score * 100))}%` } }, score.toFixed(2).replace(".", ","))),
          h("div", { class: "scale-labels" }, h("span", {}, "0, tidak mirip"), h("span", {}, "1, identik")))),
    );
  } catch (e) {
    if (mine !== turn) return;
    result.replaceChildren();
    showProblem(e.message);
  }
}

export function setup() {
  render();
  $("#cmp-samples").addEventListener("click", async (e) => {
    const pair = e.target.closest("[data-pair]")?.dataset.pair.split(",");
    if (!pair) return;
    try {
      const files = await Promise.all(pair.map(fetchSample));
      await put(0, files[0]);
      await put(1, files[1]);
      run();
    } catch (error) {
      toast(error.message);
    }
  });
  new ResizeObserver(() => [0, 1].forEach(paint)).observe($(".versus"));
}
