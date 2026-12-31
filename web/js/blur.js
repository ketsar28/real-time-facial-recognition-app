// Menyamarkan wajah sebelum foto dibagikan. Foto aslinya tidak diubah.
import { $, h, openDialog, toast } from "./dom.js";
import { canvasBlob, download } from "./files.js";

// Kotak yang besar, bukan kabur tipis: kabur tipis kadang masih bisa dikenali.
const CELLS = 6;
const MARGIN = 0.22;

/** Ganti isi satu kotak wajah dengan beberapa kotak warna rata-rata. */
export function cover(ctx, box) {
  const { width: W, height: H } = ctx.canvas;
  const left = Math.max(0, Math.floor(box.x - box.width * MARGIN));
  const top = Math.max(0, Math.floor(box.y - box.height * MARGIN));
  const width = Math.min(W, Math.ceil(box.x + box.width * (1 + MARGIN))) - left;
  const height = Math.min(H, Math.ceil(box.y + box.height * (1 + MARGIN))) - top;
  if (width <= 0 || height <= 0) return;
  const small = document.createElement("canvas");
  small.width = CELLS;
  small.height = Math.max(1, Math.round((CELLS * height) / width));
  const tiny = small.getContext("2d");
  tiny.imageSmoothingQuality = "high";
  tiny.drawImage(ctx.canvas, left, top, width, height, 0, 0, small.width, small.height);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(small, left, top, width, height);
  ctx.imageSmoothingEnabled = true;
}

export function openBlur(photo) {
  const { faces } = photo;
  const hidden = new Set(faces);
  const canvas = h("canvas", { class: "dialog-photo blur-photo", width: photo.width, height: photo.height, role: "img", "aria-label": "Pratinjau foto yang disamarkan" });
  const ctx = canvas.getContext("2d");
  const buttons = faces.map((face, i) =>
    h("button", { type: "button", "aria-label": `Samarkan ${face.name ?? `wajah ${i + 1}`}`, onclick: () => toggle(face) }, h("img", { src: face.thumb, alt: "" })));
  const save = h("button", { class: "btn btn-main", type: "button", onclick: async () => {
    try {
      download(await canvasBlob(canvas, 0.92), `${photo.name.replace(/\.[^.]+$/, "")}-samar.jpg`);
    } catch (e) {
      toast(e.message);
    }
  } }, "Unduh foto");

  function draw() {
    ctx.drawImage(photo.image, 0, 0, canvas.width, canvas.height);
    for (const face of hidden) cover(ctx, face.box);
    faces.forEach((face, i) => buttons[i].setAttribute("aria-pressed", hidden.has(face)));
    save.disabled = !hidden.size;
  }
  function toggle(face) {
    if (!hidden.delete(face)) hidden.add(face);
    draw();
  }
  function choose(wanted) {
    hidden.clear();
    for (const face of faces) if (wanted(face)) hidden.add(face);
    draw();
  }
  canvas.addEventListener("click", (e) => {
    const area = canvas.getBoundingClientRect();
    const x = ((e.clientX - area.left) / area.width) * canvas.width;
    const y = ((e.clientY - area.top) / area.height) * canvas.height;
    const face = faces.find(({ box }) => x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + box.height);
    if (face) toggle(face);
  });

  openDialog({
    title: "Samarkan wajah", wide: true,
    body: h("div", { class: "stack" },
      canvas,
      h("div", { class: "pick-row" }, buttons),
      h("div", { class: "row" },
        save,
        h("button", { class: "btn", type: "button", onclick: () => choose(() => true) }, "Semua wajah"),
        faces.some((f) => f.name) && h("button", { class: "btn", type: "button", onclick: () => choose((f) => !f.name) }, "Selain yang tersimpan")),
      h("p", { class: "hint" }, "Ketuk wajahnya untuk menyamarkan atau menampilkannya lagi.")),
  });
  draw();
  $(".btn-main", canvas.parentElement).focus();
}
