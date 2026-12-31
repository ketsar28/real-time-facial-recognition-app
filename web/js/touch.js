// Padanan sentuh untuk efek yang di komputer muncul saat ditunjuk kursor.
import { calm } from "./motion.js";

/** HP dan tablet. Sebagian HP mengaku punya kursor, jadi ukuran penunjuknya ikut diperiksa. */
export const byTouch = matchMedia("(hover: none), (pointer: coarse)");

const center = new IntersectionObserver(
  (entries) => {
    for (const { isIntersecting, target } of entries) target.classList.toggle("near", byTouch.matches && !calm() && isIntersecting);
  },
  { rootMargin: "-42% 0px -42% 0px" },
);

/** Beri kelas `near` selama elemennya melewati tengah layar, lalu kembalikan elemennya. */
export function whenNear(element) {
  center.observe(element);
  return element;
}

/**
 * Geseran jari ke samping. `move(jarak)` dipanggil selama jari bergerak, lalu `end(arah, e)` sekali:
 * 1 untuk berikutnya, -1 untuk sebelumnya, dan 0 bila bukan geseran.
 * Elemennya perlu `touch-action: pan-y`, supaya menggulir ke bawah tetap milik browser.
 */
export function swipe(element, { move, end }) {
  let start = null;
  const far = (e) => e.clientX - start.clientX;
  const stop = (e) => {
    if (e.pointerId !== start?.pointerId) return;
    const across = far(e);
    const turned = e.type === "pointerup" && Math.abs(across) > 40 && Math.abs(across) > Math.abs(e.clientY - start.clientY);
    start = null;
    end(turned ? -Math.sign(across) : 0, e);
  };
  element.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch" && e.isPrimary) start = e;
  }, { passive: true });
  element.addEventListener("pointermove", (e) => {
    if (e.pointerId === start?.pointerId) move(far(e));
  }, { passive: true });
  element.addEventListener("pointerup", stop);
  element.addEventListener("pointercancel", stop);
}
