import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";

const read = (path) => readFileSync(new URL(`../../${path}`, import.meta.url), "utf8");
const scripts = readdirSync(new URL("../../web/js/", import.meta.url));

test("judul halaman sama dengan yang dikirim server", () => {
  const block = read("web/js/main.js").match(/const TITLES = \{([^}]+)\}/)[1];
  const titles = [...block.matchAll(/(\w+): "([^"]+)"/g)].map((m) => [m[1], m[2]]);
  const server = [...read("app/pages.py").matchAll(/Page\(\s+"(\w+)",\s+"([^"]+)"/g)].map((m) => [m[1], m[2]]);
  assert.equal(titles.length, 5);
  assert.deepEqual(titles, server);
});

test("setiap berkas JavaScript dimuat lebih awal dan tersedia tanpa internet", () => {
  const html = read("web/index.html");
  const worker = read("web/sw.js");
  for (const name of scripts) {
    assert.ok(html.includes(`"/js/${name}"`), `${name} belum ada di index.html`);
    assert.ok(worker.includes(`"${name}"`), `${name} belum ada di sw.js`);
  }
});
