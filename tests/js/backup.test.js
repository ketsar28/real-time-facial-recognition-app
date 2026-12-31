import assert from "node:assert/strict";
import { test } from "node:test";
import { makeBackup, mergePeople, readBackup } from "../../web/js/backup.js";

const sample = (n) => ({ embedding: Array.from({ length: 128 }, (_, i) => (i === n ? 1 : 0)), thumb: "data:image/jpeg;base64,AAAA" });
const person = (name, ...numbers) => ({ id: name, name, samples: numbers.map(sample) });
const text = (...people) => JSON.stringify(makeBackup(people));
let id = 0;
const options = { limit: 5, newId: () => `baru-${++id}` };

test("cadangan bisa dibaca kembali dengan isi yang sama", () => {
  const [sari] = readBackup(text(person("Sari", 1, 2)));
  assert.equal(sari.name, "Sari");
  assert.deepEqual(sari.samples.map((s) => s.embedding), [sample(1).embedding, sample(2).embedding]);
  assert.ok(sari.samples.every((s) => s.model));
});

test("berkas yang bukan cadangan atau rusak ditolak", () => {
  for (const bad of ["", "bukan json", "null", "[]", "{}", '{"aplikasi":"lain","orang":[]}'])
    assert.throws(() => readBackup(bad), /bukan cadangan/);
  const damage = (change) => {
    const data = JSON.parse(text(person("Sari", 1), person("Budi", 2)));
    change(data);
    return JSON.stringify(data);
  };
  assert.throws(() => readBackup(damage((d) => (d.format = 9))), /lebih baru/);
  for (const change of [
    (d) => (d.orang = []), (d) => (d.orang[1].name = " "), (d) => (d.orang[1].samples = []), (d) => (d.orang[1] = null),
    (d) => d.orang[1].samples[0].embedding.pop(), (d) => (d.orang[1].samples[0].embedding[0] = "1"),
    (d) => (d.orang[1].samples[0].thumb = "https://contoh.com/a.jpg"),
  ]) assert.throws(() => readBackup(damage(change)), /rusak/);
});

test("orang yang sama digabung dan contohnya tidak digandakan", () => {
  const current = [person("Sari", 1, 2)];
  const { people, added } = mergePeople(current, [person("sari", 2, 3), person("Budi", 4)], options);
  assert.equal(added, 1);
  assert.deepEqual(people.map((p) => [p.name, p.samples.length]), [["Sari", 3], ["Budi", 1]]);
  assert.equal(people[0].id, "Sari");
  assert.deepEqual(mergePeople(current, [person("Sari", 1)], options), { people: [], added: 0 });
});

test("jumlah contoh per orang tetap dibatasi, yang lama didahulukan", () => {
  const { people } = mergePeople([person("Sari", 1, 2, 3, 4)], [person("Sari", 5, 6, 7)], options);
  assert.deepEqual(people[0].samples.map((s) => s.embedding.indexOf(1)), [1, 2, 3, 4, 5]);
});
