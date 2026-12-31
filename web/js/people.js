import { mergePeople } from "./backup.js";
import { MODEL } from "./format.js";

// Wajah tersimpan. Datanya hanya ada di browser ini (IndexedDB), tidak pernah disimpan server.
const MAX_SAMPLES = 5;
let database;
let cache = [];
const listeners = new Set();

function open() {
  database ??= new Promise((resolve, reject) => {
    const request = indexedDB.open("kenali-wajah", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("orang", { keyPath: "id" });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(new Error("Browser ini tidak mengizinkan penyimpanan, jadi wajah tidak bisa disimpan."));
  });
  return database;
}

async function run(mode, action) {
  const db = await open();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("orang", mode);
    const request = action(tx.objectStore("orang"));
    tx.oncomplete = () => resolve(request?.result);
    tx.onerror = tx.onabort = () => reject(new Error("Data gagal disimpan. Ruang penyimpanan browser mungkin penuh."));
  });
}

async function refresh() {
  cache = (await run("readonly", (store) => store.getAll())).sort((a, b) => a.name.localeCompare(b.name, "id"));
  listeners.forEach((fn) => fn(cache));
}

const newId = () => crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;

export const people = () => cache;
export const onPeople = (fn) => listeners.add(fn);
export const loadPeople = refresh;

/** Nama yang sama berarti orang yang sama: contohnya ditambahkan, bukan dibuat baru. */
export async function addSample(name, embedding, thumb) {
  const known = cache.find((p) => p.name.toLowerCase() === name.toLowerCase());
  const person = known ?? { id: newId(), name, samples: [] };
  // Tanpa izin ini browser boleh menghapus data saat ruangnya habis.
  if (!cache.length) navigator.storage?.persist?.().catch(() => {});
  const samples = [...person.samples, { embedding, thumb, model: MODEL }].slice(-MAX_SAMPLES);
  await run("readwrite", (store) => store.put({ ...person, samples }));
  await refresh();
  return { added: Boolean(known), count: samples.length };
}

/** Masukkan orang dari cadangan. Data yang sudah ada tidak dihapus. */
export async function restorePeople(incoming) {
  const merged = mergePeople(cache, incoming, { limit: MAX_SAMPLES, newId });
  if (merged.people.length) await run("readwrite", (store) => merged.people.forEach((person) => store.put(person)));
  await refresh();
  return { added: merged.added, updated: merged.people.length - merged.added };
}

export async function renamePerson(id, name) {
  const person = cache.find((p) => p.id === id);
  if (!person) return;
  if (cache.some((p) => p.id !== id && p.name.toLowerCase() === name.toLowerCase()))
    throw new Error(`Nama ${name} sudah dipakai. Pilih nama lain.`);
  await run("readwrite", (store) => store.put({ ...person, name }));
  await refresh();
}

export async function removePerson(id) {
  await run("readwrite", (store) => store.delete(id));
  await refresh();
}

export async function removeEveryone() {
  await run("readwrite", (store) => store.clear());
  await refresh();
}
