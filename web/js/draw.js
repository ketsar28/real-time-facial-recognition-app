// Menggambar bingkai wajah di atas video atau foto.
import { EMOTIONS } from "./format.js";

const ACCENT = "#f7bd2c";
const INK = "#17191a";

function chip(ctx, text, x, y, size, fill) {
  ctx.font = `650 ${size}px "Hanken Grotesk", system-ui, sans-serif`;
  const pad = size * 0.5;
  const width = ctx.measureText(text).width + pad * 2;
  const height = size * 1.65;
  const left = Math.max(0, Math.min(x, ctx.canvas.width / (ctx.ratio ?? 1) - width));
  ctx.fillStyle = fill;
  ctx.fillRect(left, y, width, height);
  ctx.fillStyle = INK;
  ctx.textBaseline = "middle";
  ctx.fillText(text, left + pad, y + height / 2 + size * 0.04);
  return height;
}

function brackets(ctx, { x, y, width, height }, line) {
  const arm = Math.min(width, height) * 0.24;
  ctx.beginPath();
  for (const [cx, cy, dx, dy] of [
    [x, y, 1, 1], [x + width, y, -1, 1], [x + width, y + height, -1, -1], [x, y + height, 1, -1],
  ]) {
    ctx.moveTo(cx + arm * dx, cy);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx, cy + arm * dy);
  }
  ctx.lineWidth = line + 2;
  ctx.strokeStyle = "rgb(0 0 0 / 45%)";
  ctx.stroke();
  ctx.lineWidth = line;
  ctx.strokeStyle = ACCENT;
  ctx.stroke();
}

/**
 * faces: [{ box, title, emotion, dim }]. scale mengubah piksel gambar ke piksel kanvas.
 * mirror diisi lebar gambar bila tampilannya dicerminkan (kamera depan).
 */
export function drawFaces(ctx, faces, { scale = 1, mirror = 0, font = 13 } = {}) {
  for (const face of faces) {
    const { x, y, width, height } = face.box;
    const box = {
      x: (mirror ? mirror - x - width : x) * scale, y: y * scale, width: width * scale, height: height * scale,
    };
    ctx.globalAlpha = face.dim ? 0.35 : 1;
    brackets(ctx, box, Math.max(2, font / 5));
    const roomy = box.width >= font * 5.5;
    if (face.title) {
      const text = roomy ? face.title : face.title.split(" ").slice(0, 1).join("");
      const top = box.y - font * 1.65 - 4;
      chip(ctx, text, box.x, Math.max(0, top), font, ACCENT);
    }
    const mood = EMOTIONS[face.emotion];
    if (mood && roomy) chip(ctx, mood.label, box.x, box.y + box.height + 4, font, mood.color);
  }
  ctx.globalAlpha = 1;
}

/** Samakan ukuran kanvas dengan elemennya, tajam di layar beresolusi tinggi. */
export function fitCanvas(canvas) {
  const ratio = Math.min(2, devicePixelRatio || 1);
  const { clientWidth: w, clientHeight: h } = canvas;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.ratio = ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return ctx;
}

/** Potongan wajah kecil untuk daftar wajah tersimpan. */
export function faceThumb(source, box, size = 112) {
  const side = Math.max(box.width, box.height) * 1.35;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#17191a";
  ctx.fillRect(0, 0, size, size);
  const x = box.x + box.width / 2 - side / 2;
  const y = box.y + box.height / 2 - side / 2;
  ctx.drawImage(source, x, y, side, side, 0, 0, size, size);
  return canvas.toDataURL("image/jpeg", 0.85);
}
