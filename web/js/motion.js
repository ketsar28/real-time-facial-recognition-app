// Gerakan yang dipakai bersama. Semuanya diam bila pengguna memilih "kurangi gerakan" di perangkatnya.
const query = matchMedia("(prefers-reduced-motion: reduce)");

export const calm = () => query.matches;
export const clamp = (value, low = 0, high = 1) => Math.min(high, Math.max(low, value));
export const mix = (from, to, k) => from + (to - from) * k;
export const ease = (t) => 1 - (1 - clamp(t)) ** 3;
/** Bagian perjalanan dari `from` ke `to`, dihaluskan di kedua ujungnya. */
export const between = (value, from, to) => {
  const t = clamp((value - from) / (to - from));
  return t * t * (3 - 2 * t);
};

/** Ubah halaman lewat `change`, dengan peralihan halus bila browser mendukungnya. */
export function transition(change, kind = "halaman") {
  if (calm() || document.hidden || !document.startViewTransition) return change();
  const root = document.documentElement;
  root.dataset.move = kind;
  const move = document.startViewTransition(change);
  // Peralihan yang terpotong oleh klik berikutnya bukan galat.
  move.ready.catch(() => {});
  move.finished.catch(() => {}).then(() => delete root.dataset.move);
}

/** Angka yang berjalan dari 0. `write` dipanggil di setiap langkah, terakhir dengan nilai pastinya. */
export function countUp(value, write, duration = 900) {
  if (calm()) return write(value);
  const start = performance.now();
  const step = (now) => {
    const t = clamp((now - start) / duration);
    write(t < 1 ? value * ease(t) : value);
    if (t < 1) requestAnimationFrame(step);
  };
  write(0);
  requestAnimationFrame(step);
}

/** Jalankan `draw(now)` di setiap gambar layar sampai hasilnya false. Hanya ada satu putaran. */
export function loop(draw) {
  let frame = 0;
  const step = (now) => {
    frame = 0;
    if (draw(now) !== false) wake();
  };
  const wake = () => (frame ||= requestAnimationFrame(step));
  return wake;
}

/** Elemen bertanda data-reveal muncul saat digulir ke layar. Tanpa JavaScript semuanya tetap terlihat. */
export function reveal(root = document) {
  if (calm()) return;
  const seen = new IntersectionObserver(
    (entries) => {
      let order = 0;
      for (const { isIntersecting, target } of entries) {
        if (!isIntersecting) continue;
        seen.unobserve(target);
        target.animate(
          [{ opacity: 0, transform: "translateY(26px)" }, { opacity: 1, transform: "none" }],
          { duration: 620, delay: Math.min(order++, 6) * 80, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)", fill: "backwards" },
        );
      }
    },
    { rootMargin: "0px 0px -6% 0px" },
  );
  for (const el of root.querySelectorAll("[data-reveal]")) seen.observe(el);
}
