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

/** Lima titik wajah dan garis di antaranya: mata, hidung, dan sudut mulut. */
export function drawPoints(ctx, points, size, alpha = 1) {
  const [right, left, nose, mouthRight, mouthLeft] = points;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.beginPath();
  for (const path of [[right, left, nose, right], [nose, mouthRight, mouthLeft, nose]])
    path.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.lineWidth = Math.max(1, size * 0.4);
  ctx.strokeStyle = "rgb(247 189 44 / 60%)";
  ctx.stroke();
  ctx.fillStyle = ACCENT;
  for (const [x, y] of points) {
    ctx.beginPath();
    ctx.arc(x, y, size, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

/** Sapuan cahaya dari atas ke bawah. `t` berjalan dari 0 sampai 1. */
export function drawSweep(ctx, width, height, t) {
  const tail = height * 0.28;
  const y = t * (height + tail);
  const glow = ctx.createLinearGradient(0, y - tail, 0, y);
  glow.addColorStop(0, "rgb(247 189 44 / 0%)");
  glow.addColorStop(1, "rgb(247 189 44 / 34%)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, y - tail, width, tail);
  ctx.fillStyle = ACCENT;
  ctx.fillRect(0, y - 1, width, 2);
}

/**
 * faces: [{ box, title, emotion, dim, lock, points }]. scale mengubah piksel gambar ke piksel kanvas.
 * mirror diisi lebar gambar bila tampilannya dicerminkan (kamera depan). lock berjalan dari 0
 * sampai 1 saat bingkai menutup ke wajah, dan points berisi lima titik wajah bila ingin digambar.
 */
export function drawFaces(ctx, faces, { scale = 1, mirror = 0, font = 13 } = {}) {
  for (const face of faces) {
    const { x, y, width, height } = face.box;
    const box = {
      x: (mirror ? mirror - x - width : x) * scale, y: y * scale, width: width * scale, height: height * scale,
    };
    const lock = face.lock ?? 1;
    if (lock <= 0) continue;
    const spread = (1 - lock) * 0.45;
    ctx.globalAlpha = (face.dim ? 0.35 : 1) * Math.min(1, lock * 1.6);
    brackets(ctx, {
      x: box.x - box.width * spread, y: box.y - box.height * spread,
      width: box.width * (1 + spread * 2), height: box.height * (1 + spread * 2),
    }, Math.max(2, font / 5));
    if (face.points && lock > 0.6)
      drawPoints(ctx, face.points.map(([px, py]) => [(mirror ? mirror - px : px) * scale, py * scale]), Math.max(1.6, font / 7), (lock - 0.6) / 0.4);
    if (lock < 0.85) continue; // tulisan menyusul setelah bingkainya mengunci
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
