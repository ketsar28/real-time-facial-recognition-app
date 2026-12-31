import assert from "node:assert/strict";
import { existsSync, readdirSync } from "node:fs";
import { test } from "node:test";

// Galeri ikut memakai kemampuan layar sentuh milik browser, yang tidak ada di sini.
globalThis.matchMedia = () => ({ matches: false });
globalThis.IntersectionObserver = class {};
const { GROUPS, PAIRS, PORTRAITS, shuffled } = await import("../../web/js/gallery.js");

const img = new URL("../../web/img/", import.meta.url);
const all = [...GROUPS, ...PORTRAITS, ...PAIRS.flatMap((p) => p.photos)];

test("setiap foto contoh ada berkasnya, dan tidak ada berkas yang menganggur", () => {
  const used = new Set(all.flatMap((s) => [s.file, s.thumb]));
  for (const path of used) assert.ok(existsSync(new URL(path, img)), path);
  for (const name of readdirSync(new URL("contoh/", img))) assert.ok(used.has(`contoh/${name}`), `${name} tidak dipakai`);
});

test("contoh di galeri tidak ada yang kembar dan semuanya punya nama", () => {
  const labels = [...GROUPS, ...PORTRAITS].map((s) => s.label);
  assert.ok(labels.every(Boolean));
  assert.equal(new Set(labels).size, labels.length);
});

test("pilihan acak tidak berulang dan tidak mengubah daftar aslinya", () => {
  const before = [...PORTRAITS];
  for (let i = 0; i < 50; i++) assert.equal(new Set(shuffled(PORTRAITS, 4)).size, 4);
  assert.deepEqual(PORTRAITS, before);
  assert.deepEqual(shuffled([1, 2], 5).sort(), [1, 2]);
});
