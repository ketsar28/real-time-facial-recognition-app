// Pembuka beranda: foto contoh memenuhi layar dan bingkai berpindah dari wajah ke wajah.
// Pengunjung bisa menunjuk atau menyentuh wajah mana pun.
import { $ } from "./dom.js";
import { drawFaces, drawSweep, fitCanvas } from "./draw.js";
import { calm, clamp, ease, loop, mix } from "./motion.js";
import { GROUP } from "./sample.js";
import { swipe } from "./touch.js";

const SWEEP = 1500; // lama sapuan pertama
const STAY = 3400; // lama singgah di satu wajah
const FACES = { top: 179, bottom: 615, left: 194, right: 1408 }; // daerah berisi wajah di foto

const root = $("#cam-hero");
const image = $("#cam-idle");
const overlay = $("#hero-overlay");
const copy = $("#hero-copy");

let born = 0;
let active = 0;
let since = 0;
let held = false;
let drag = 0; // jarak geseran jari
let onScreen = true;
let running = false;
let rest = 0; // jeda sampai pindah ke wajah berikutnya
let last = 0;
let base = null;
const view = { x: 0, y: 0, scale: 0 };
/** Urutan wajah dari kiri ke kanan, untuk geseran jari. */
const order = GROUP.faces.map((_, i) => i).sort((a, b) => GROUP.faces[a].box.x - GROUP.faces[b].box.x);
const locks = GROUP.faces.map(() => 0);

const center = ({ box }) => [box.x + box.width / 2, box.y + box.height / 2];

/** Letakkan semua wajah di antara bilah atas dan tulisan. */
function measure() {
  const width = root.clientWidth;
  const top = $(".top").offsetHeight + 16;
  const room = Math.max(120, copy.offsetTop - top);
  const tall = FACES.bottom - FACES.top;
  // Fotonya harus sampai ke bagian yang sudah gelap, supaya tepi bawahnya tidak terlihat.
  const scale = Math.max(width / GROUP.width, (room * 0.7) / tall, (root.clientHeight * 0.8) / GROUP.height);
  const y = Math.min(0, top + (room - tall * scale) / 2 - FACES.top * scale);
  base = { width, scale, y, middle: top + room / 2 };
}

/** Letak foto yang dituju: sedikit mendekat ke wajah aktif, tanpa membuka tepi foto. */
function aim() {
  const [cx, cy] = center(GROUP.faces[active]);
  const near = calm() ? 1 : 1.07;
  const scale = base.scale * near;
  const x = mix(base.width / 2 - (GROUP.width / 2) * scale, base.width / 2 - cx * scale, GROUP.width * base.scale > base.width * 1.2 ? 1 : 0.12);
  const lift = cy * (scale - base.scale);
  return { scale, x: clamp(x + drag, base.width - GROUP.width * scale, 0), y: Math.min(0, base.y - lift) };
}

function draw(now) {
  clearTimeout(rest);
  if (!running || !onScreen) return false;
  if (!base) measure();
  const elapsed = Math.min(60, now - last);
  last = now;
  born ||= now;
  const age = now - born;
  if (!held && !calm() && age > SWEEP + 500 && now - since > STAY) {
    active = (active + 3) % GROUP.faces.length;
    since = now;
  }
  const goal = aim();
  const k = view.scale && !calm() ? 1 - Math.exp(-elapsed / (drag ? 50 : 230)) : 1;
  const arrived = Math.hypot(goal.x - view.x, goal.y - view.y) < 0.3;
  for (const key of ["x", "y", "scale"]) view[key] = arrived ? goal[key] : mix(view[key], goal[key], k);

  const ctx = fitCanvas(overlay);
  const sweep = calm() ? 2 : age / SWEEP;
  const line = sweep * overlay.clientHeight * 1.28;
  const faces = GROUP.faces.map((face, i) => {
    // Bingkai muncul begitu sapuan melewati wajahnya.
    const passed = line > view.y + (face.box.y + face.box.height) * view.scale;
    locks[i] = passed ? (calm() ? 1 : clamp(locks[i] + elapsed / 420)) : 0;
    const chosen = i === active && sweep > 1.2;
    return {
      box: { ...face.box, x: face.box.x + view.x / view.scale, y: face.box.y + view.y / view.scale },
      points: chosen && face.points.map(([x, y]) => [x + view.x / view.scale, y + view.y / view.scale]),
      emotion: chosen ? face.emotion : null,
      dim: !chosen && sweep > 1.2,
      lock: ease(locks[i]),
    };
  });
  drawFaces(ctx, faces, { scale: view.scale, font: overlay.clientWidth < 760 ? 12 : 15 });
  if (sweep < 1) drawSweep(ctx, overlay.clientWidth, overlay.clientHeight, sweep);
  // Diubah paling akhir, supaya browser tidak menghitung ulang tata letak di tengah penggambaran.
  image.style.transform = `translate3d(${view.x}px, ${view.y}px, 0) scale(${view.scale})`;
  if (calm()) return false;
  // Begitu semuanya diam, penggambaran berhenti sampai waktunya pindah wajah.
  if (!arrived || age < SWEEP + 500 || locks.some((lock) => lock < 1)) return true;
  if (!held) rest = setTimeout(wake, Math.max(0, STAY - (now - since)) + 20);
  return false;
}
const wake = loop(draw);

function pointed(e) {
  if (!view.scale) return -1;
  const area = root.getBoundingClientRect();
  const x = (e.clientX - area.left - view.x) / view.scale;
  const y = (e.clientY - area.top - view.y) / view.scale;
  return GROUP.faces.findIndex(({ box }) =>
    x > box.x - 26 && x < box.x + box.width + 26 && y > box.y - 26 && y < box.y + box.height + 26);
}

export function setup() {
  const pick = (e) => {
    const index = pointed(e);
    held = index >= 0;
    if (!held || index === active) return;
    active = index;
    since = performance.now();
    wake();
  };
  root.addEventListener("pointermove", (e) => e.pointerType !== "touch" && pick(e), { passive: true });
  // Di layar sentuh: ketuk wajahnya, atau geser untuk pindah ke wajah di sebelahnya.
  swipe(root, {
    move: (far) => {
      held = true;
      drag = far;
      wake();
    },
    end: (step, e) => {
      drag = 0;
      since = performance.now();
      if (step) active = order[clamp(order.indexOf(active) + step, 0, order.length - 1)];
      else if (e.type === "pointerup") pick(e);
      wake();
    },
  });
  root.addEventListener("pointerleave", () => {
    held = false;
    wake();
  });
  new ResizeObserver(() => {
    if (!root.clientWidth) return;
    measure();
    view.scale = 0;
    wake();
  }).observe(root);
  new IntersectionObserver(([entry]) => {
    onScreen = entry.isIntersecting;
    if (onScreen) wake();
  }).observe(root);
}

export function play(on) {
  running = on;
  if (!on) return;
  last = performance.now();
  wake();
}
