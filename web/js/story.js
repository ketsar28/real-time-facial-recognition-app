// Adegan gulir di beranda: perjalanan satu wajah dari foto sampai dikenali.
// Semuanya digambar dari satu angka, yaitu sejauh mana adegannya sudah digulir.
import { $ } from "./dom.js";
import { drawFaces, drawPoints, drawSweep, fitCanvas } from "./draw.js";
import { loadImage } from "./files.js";
import { EMOTIONS } from "./format.js";
import { between, calm, clamp, loop, mix } from "./motion.js";
import { ALIKE, FIRST, SECOND } from "./sample.js";

const YELLOW = "#f7bd2c";
const PALE = "#eeefea";
const FONT = '"Hanken Grotesk", system-ui, sans-serif';

const root = $("#cam-story");
const canvas = $("#story-canvas");
const pin = $(".story-pin");
const steps = [...root.querySelectorAll(".story-step")];
let pictures = null;
let running = false;
let current = -1;
let shown = -1;

const tilt = ([right, left]) => Math.atan2(left[1] - right[1], left[0] - right[0]);
const middle = ({ box }) => [box.x + box.width / 2, box.y + box.height / 2];

/** Bagian foto yang tampil: titik tengah, lebar, dan kemiringan. `k` 0 untuk foto utuh, 1 untuk wajahnya. */
function crop(photo, k) {
  const [x, y] = middle(photo);
  const whole = Math.min(photo.width, photo.height);
  return {
    x: mix(photo.width / 2, x, k), y: mix(whole / 2, y, k),
    side: mix(whole, photo.box.height * 1.55, k), turn: tilt(photo.points) * k,
  };
}

/** Gambar foto di dalam persegi yang bisa membulat, lalu kembalikan pengubah titik foto ke kanvas. */
function portrait(ctx, photo, picture, part, spot) {
  const scale = spot.size / part.side;
  const half = spot.size / 2;
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(spot.x - half, spot.y - half, spot.size, spot.size, mix(10, half, spot.round));
  ctx.clip();
  ctx.translate(spot.x, spot.y);
  ctx.rotate(-part.turn);
  ctx.drawImage(picture, -part.x * scale, -part.y * scale, photo.width * scale, photo.height * scale);
  ctx.restore();
  const cos = Math.cos(-part.turn), sin = Math.sin(-part.turn);
  return ([px, py]) => {
    const dx = (px - part.x) * scale, dy = (py - part.y) * scale;
    return [spot.x + dx * cos - dy * sin, spot.y + dx * sin + dy * cos];
  };
}

/** 128 angka sebagai cincin garis. Garis ke luar bernilai positif, ke dalam negatif. */
function ring(ctx, code, spot, grow, alpha) {
  if (grow <= 0) return;
  const inner = spot.size / 2 + spot.size * 0.2;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.lineWidth = Math.max(1.2, (inner * Math.PI * 2) / code.length * 0.5);
  code.forEach((value, i) => {
    const t = clamp(grow * 1.6 - (i / code.length) * 0.6);
    if (!t) return;
    const angle = (i / code.length) * Math.PI * 2 - Math.PI / 2;
    const long = (value / 26) * spot.size * 0.17 * t;
    ctx.strokeStyle = value >= 0 ? YELLOW : PALE;
    ctx.beginPath();
    ctx.moveTo(spot.x + Math.cos(angle) * inner, spot.y + Math.sin(angle) * inner);
    ctx.lineTo(spot.x + Math.cos(angle) * (inner + long), spot.y + Math.sin(angle) * (inner + long));
    ctx.stroke();
  });
  ctx.restore();
}

/** Tulis teks. Bila `room` diisi, hurufnya mengecil sampai muat di lebar itu. */
function say(ctx, text, x, y, size, { weight = 600, color = PALE, align = "left", room = Infinity } = {}) {
  ctx.font = `${weight} ${size}px ${FONT}`;
  const wide = ctx.measureText(text).width;
  if (wide > room) ctx.font = `${weight} ${(size * room) / wide}px ${FONT}`;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = "alphabetic";
  ctx.fillText(text, x, y);
  ctx.textAlign = "left";
}

function readings(ctx, x, y, width, size, k) {
  const room = canvas.clientWidth - x - 2;
  ctx.save();
  ctx.globalAlpha = k;
  say(ctx, "20 sampai 29", x, y, size * 1.75, { weight: 700, room });
  say(ctx, "tahun, perkiraan usia", x, y + size * 1.5, size, { weight: 450, room });
  Object.entries(EMOTIONS).slice(0, 5).forEach(([key, { label, color }], i) => {
    const top = y + size * (3.4 + i * 1.95);
    const t = between(k, 0.15 + i * 0.1, 0.6 + i * 0.1);
    say(ctx, label, x, top + size * 0.35, size, { weight: 500 });
    ctx.fillStyle = "rgb(238 239 234 / 14%)";
    ctx.fillRect(x, top + size * 0.65, width, size * 0.42);
    ctx.fillStyle = color;
    ctx.fillRect(x, top + size * 0.65, width * (key === FIRST.emotion ? 1 : 0) * t, size * 0.42);
  });
  ctx.restore();
}

function draw(progress) {
  const ctx = fitCanvas(canvas);
  const { clientWidth: width, clientHeight: height } = canvas;
  const [first, second] = pictures;
  const at = progress * steps.length;
  const size = Math.min(width, height) * 0.94;
  const cx = width / 2, cy = height / 2;
  const font = clamp(size / 30, 12, 18);

  const near = between(at, 0.75, 1.45); // mendekat dan meluruskan
  const aside = between(at, 1.85, 2.35) * (1 - between(at, 2.8, 3.2)); // memberi tempat untuk bacaan
  const small = between(at, 2.8, 3.3); // mengecil di dalam cincin
  const pair = between(at, 3.85, 4.4); // bergeser karena foto kedua datang

  const spot = {
    x: mix(cx - size * 0.24 * aside, cx - size * 0.27, pair),
    y: mix(cy, cy - size * 0.12, pair),
    size: size * mix(mix(1, 0.5, aside), mix(0.4, 0.26, pair), small),
    round: small,
  };
  const place = portrait(ctx, FIRST, first, crop(FIRST, near), spot);

  const sweep = between(at, 0, 0.38);
  if (sweep < 1) {
    ctx.save();
    ctx.translate(spot.x - spot.size / 2, spot.y - spot.size / 2);
    ctx.beginPath();
    ctx.rect(0, 0, spot.size, spot.size);
    ctx.clip();
    drawSweep(ctx, spot.size, spot.size, sweep);
    ctx.restore();
  }
  const lock = between(at, 0.2, 0.55) * (1 - between(at, 2.75, 3));
  if (lock > 0) {
    const [x, y] = place(middle(FIRST));
    const scale = spot.size / crop(FIRST, near).side;
    const box = { width: FIRST.box.width * scale, height: FIRST.box.height * scale };
    drawFaces(ctx, [{ box: { ...box, x: x - box.width / 2, y: y - box.height / 2 }, lock }], { font: 15 });
  }
  const points = between(at, 0.95, 1.4) * (1 - between(at, 2.7, 3));
  if (points > 0) drawPoints(ctx, FIRST.points.map(place), clamp(spot.size / 110, 2, 5), points);
  if (aside > 0) readings(ctx, cx + size * 0.08, cy - size * 0.19, size * 0.4, font, aside);

  const twin = { x: cx + size * mix(0.75, 0.27, pair), y: spot.y, size: size * 0.26, round: 1 };
  ring(ctx, FIRST.code, spot, between(at, 3.1, 3.8), 1);
  if (pair <= 0) return;
  ctx.save();
  ctx.globalAlpha = pair;
  portrait(ctx, SECOND, second, crop(SECOND, 1), twin);
  ctx.restore();
  ring(ctx, SECOND.code, twin, between(at, 4.1, 4.6), pair);

  const score = between(at, 4.35, 4.8);
  const left = cx - size * 0.4, wide = size * 0.8, line = cy + size * 0.36;
  ctx.save();
  ctx.globalAlpha = between(at, 4.25, 4.45);
  say(ctx, (ALIKE * score).toFixed(2).replace(".", ","), cx, cy + size * 0.27, font * 3, { weight: 700, align: "center" });
  ctx.fillStyle = "rgb(238 239 234 / 16%)";
  ctx.fillRect(left, line, wide, 6);
  ctx.fillStyle = YELLOW;
  ctx.fillRect(left, line, wide * ALIKE * score, 6);
  ctx.fillStyle = PALE;
  ctx.fillRect(left + wide * 0.46 - 1, line - 7, 2, 20);
  say(ctx, "0,46 batas orang yang sama", left + wide * 0.46, line + 20 + font, font, { weight: 500, align: "center" });
  ctx.restore();
}

const wake = loop(() => {
  if (!running || !pictures || !canvas.clientWidth) return false;
  const area = root.getBoundingClientRect();
  const progress = calm() ? 0.97 : clamp(-area.top / Math.max(1, area.height - pin.offsetHeight));
  if (progress !== shown) {
    shown = progress;
    draw(progress);
  }
  const index = Math.min(steps.length - 1, Math.floor(progress * steps.length));
  if (index !== current) {
    current = index;
    steps.forEach((step, i) => step.classList.toggle("on", i === index));
  }
  return false; // digambar lagi hanya saat digulir atau ukurannya berubah
});

const redraw = () => {
  shown = -1;
  wake();
};

export function setup() {
  addEventListener("scroll", wake, { passive: true });
  new ResizeObserver(redraw).observe(canvas);
  // Fotonya baru dimuat saat pengunjung mulai menggulir.
  const near = new IntersectionObserver(
    async ([entry]) => {
      if (!entry.isIntersecting) return;
      near.disconnect();
      try {
        pictures = await Promise.all([loadImage(FIRST.src), loadImage(SECOND.src), document.fonts.ready]);
        redraw();
      } catch {
        root.classList.add("no-picture"); // tulisannya tetap bisa dibaca
      }
    },
    { rootMargin: "-8px 0px" },
  );
  near.observe(root);
}

export function play(on) {
  running = on;
  if (on) redraw();
}
