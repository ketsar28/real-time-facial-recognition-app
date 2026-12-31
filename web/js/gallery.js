// Foto contoh yang bisa dicoba di halaman Foto dan Bandingkan. Semuanya foto NASA di web/img.
// Menambah contoh: taruh NAMA.webp dan NAMA-kecil.webp di web/img/contoh, lalu tulis di daftar ini.
import { h, openDialog, toast } from "./dom.js";
import { fetchSample } from "./files.js";
import { whenNear } from "./touch.js";

const face = (id, label) => ({ label, file: `contoh/${id}.webp`, thumb: `contoh/${id}-kecil.webp` });

const first = (letter, label) => ({ label, file: `contoh-${letter}.jpg`, thumb: `kecil-${letter}.webp` });

export const GROUPS = [
  face("swafoto-sepuluh", "Swafoto sepuluh orang"),
  face("empat-astronaut", "Empat astronaut"),
  face("swafoto-berdua", "Swafoto berdua"),
  face("awak-stasiun", "Tujuh awak stasiun"),
];

export const PORTRAITS = [
  face("jessica-meir", "Jessica Meir"),
  face("victor-glover", "Victor Glover"),
  face("mae-jemison", "Mae Jemison"),
  face("koichi-wakata", "Koichi Wakata"),
  face("stephanie-wilson", "Stephanie Wilson"),
  face("leland-melvin", "Leland Melvin"),
  face("ellen-ochoa", "Ellen Ochoa"),
  face("frank-rubio", "Frank Rubio"),
  face("jasmin-moghbeli", "Jasmin Moghbeli"),
  face("charles-bolden", "Charles Bolden"),
  face("nicole-mann", "Nicole Mann"),
  face("raja-chari", "Raja Chari"),
  face("kayla-barron", "Kayla Barron"),
  face("luke-delaney", "Luke Delaney"),
  first("a", "Sunita Williams"),
  face("scott-kelly", "Scott Kelly"),
];

export const PAIRS = [
  { label: "Orang yang sama, beda 19 tahun", photos: [first("a"), first("b")] },
  { label: "Dua orang berbeda", photos: [first("a"), first("c")] },
  { label: "Saudara kembar, apakah tertukar?", photos: [face("scott-kelly"), face("mark-kelly")] },
  { label: "Orang yang sama, beda 23 tahun", photos: [face("charles-bolden-1986"), face("charles-bolden")] },
  { label: "Orang yang sama, beda 13 tahun", photos: [face("stephanie-wilson"), face("stephanie-wilson-2020")] },
  { label: "Dua orang yang sekilas mirip", photos: [face("jasmin-moghbeli"), face("jessica-meir")] },
  { label: "Orang yang sama, beda 15 tahun", photos: [face("koichi-wakata-1992"), face("koichi-wakata")] },
  { label: "Dua pria berbeda", photos: [face("victor-glover"), face("leland-melvin")] },
  { label: "Orang yang sama, beda 20 tahun", photos: [face("scott-kelly"), face("scott-kelly-2019")] },
];

/** Beberapa isi daftar yang dipilih acak, tanpa pengulangan. */
export function shuffled(list, count) {
  const rest = [...list];
  return Array.from({ length: Math.min(count, rest.length) }, () => rest.splice(Math.floor(Math.random() * rest.length), 1)[0]);
}

/** Buka satu atau beberapa foto contoh, lalu serahkan berkasnya. */
export async function openSamples(samples, onfiles) {
  try {
    await onfiles(await Promise.all(samples.map((s) => fetchSample(s.file))));
  } catch (e) {
    toast(e.message);
  }
}

export const thumb = (sample, width, height) =>
  h("img", { src: `/img/${sample.thumb}`, width: String(width), height: String(height), alt: "", loading: "lazy" });

/** Tanpa internet foto tidak bisa dianalisis, jadi contohnya baru dipasang setelah tersambung. */
export function whenOnline(show) {
  if (navigator.onLine) show();
  else addEventListener("online", show, { once: true });
}

export function tiles(samples, onpick) {
  return samples.map((sample) => {
    const wide = GROUPS.includes(sample);
    return h("li", { class: wide ? "wide" : undefined },
      whenNear(h("button", { type: "button", onclick: () => onpick(sample) }, thumb(sample, wide ? 360 : 176, 220), h("span", {}, sample.label))));
  });
}

/** Galeri dalam dialog, dipakai saat halamannya sudah berisi foto. */
export function chooseSample(onfiles, samples = [...GROUPS, ...PORTRAITS]) {
  const dialog = openDialog({
    title: "Pilih foto contoh", wide: true,
    body: h("ul", { class: "gallery" }, tiles(samples, (sample) => {
      dialog.close();
      openSamples([sample], onfiles);
    })),
  });
}
