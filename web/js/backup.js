// Cadangan wajah tersimpan dalam satu berkas JSON. Semuanya terjadi di browser.
import { MODEL } from "./format.js";

const APP = "kenali-wajah";
const FORMAT = 1;
const LENGTH = 128;
export const MAX_BYTES = 100 * 1024 * 1024; // ratusan orang dengan lima contoh masih jauh di bawahnya

export const makeBackup = (people, now = new Date()) => ({
  aplikasi: APP, format: FORMAT, dibuat: now.toISOString(),
  orang: people.map(({ name, samples }) => ({
    name, samples: samples.map(({ embedding, thumb, model = MODEL }) => ({ embedding, thumb, model })),
  })),
});

const goodSample = (s) =>
  Array.isArray(s?.embedding) && s.embedding.length === LENGTH && s.embedding.every(Number.isFinite)
  && typeof s.thumb === "string" && s.thumb.startsWith("data:image/jpeg;base64,") && s.thumb.length < 200_000
  && (s.model === undefined || typeof s.model === "string");

/** Isi berkas diperiksa seluruhnya lebih dulu. Satu bagian yang rusak membatalkan semuanya. */
export function readBackup(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    data = null;
  }
  if (data?.aplikasi !== APP || !Array.isArray(data.orang)) throw new Error("Berkas ini bukan cadangan dari Kenali Wajah.");
  if (data.format !== FORMAT) throw new Error("Cadangan ini dibuat versi yang lebih baru. Muat ulang halaman, lalu coba lagi.");
  const people = data.orang.map((person) => ({
    name: typeof person?.name === "string" ? person.name.trim().replace(/\s+/g, " ").slice(0, 40) : "",
    samples: Array.isArray(person?.samples) ? person.samples : [],
  }));
  if (!people.length || people.some((p) => !p.name || !p.samples.length || !p.samples.every(goodSample)))
    throw new Error("Berkas cadangan ini rusak atau tidak lengkap. Tidak ada data yang diubah.");
  return people;
}

/**
 * Gabungkan cadangan ke daftar yang ada. Nama yang sama berarti orang yang sama, contoh yang
 * persis sama tidak digandakan, dan contoh yang sudah ada didahulukan bila tempatnya habis.
 */
export function mergePeople(current, incoming, { limit, newId }) {
  const changed = new Map();
  let added = 0;
  for (const { name, samples } of incoming) {
    const key = name.toLowerCase();
    let person = changed.get(key) ?? current.find((p) => p.name.toLowerCase() === key);
    if (!person) {
      person = { id: newId(), name, samples: [] };
      added++;
    }
    const seen = new Set(person.samples.map((s) => s.embedding.join()));
    const fresh = samples.filter((s) => !seen.has(s.embedding.join()) && seen.add(s.embedding.join()));
    if (fresh.length) changed.set(key, { ...person, samples: [...person.samples, ...fresh].slice(0, limit) });
  }
  return { people: [...changed.values()], added };
}
