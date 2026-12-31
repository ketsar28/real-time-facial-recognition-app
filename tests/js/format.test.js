import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { EMOTIONS, MATCH, MAYBE, MODEL, ageText, csvCell, decimal, durationText, genderText, identity, noteText, recognize, saveHint, similarity, toCsv, topEmotions, verdictOf } from "../../web/js/format.js";

test("batas dan daftar ekspresi sama dengan yang dipakai server", () => {
  const engine = readFileSync(new URL("../../app/engine.py", import.meta.url), "utf8");
  assert.equal(Number(engine.match(/^MATCH_THRESHOLD = ([\d.]+)/m)[1]), MATCH);
  assert.equal(Number(engine.match(/^MAYBE_THRESHOLD = ([\d.]+)/m)[1]), MAYBE);
  const names = [...engine.match(/^EMOTIONS = \((.+)\)/m)[1].matchAll(/"(\w+)"/g)].map((m) => m[1]);
  assert.deepEqual(names, Object.keys(EMOTIONS));
});

test("kemiripan", () => {
  assert.equal(similarity([1, 0], [5, 0]), 1);
  assert.equal(similarity([1, 0], [0, 1]), 0);
  assert.equal(similarity([0, 0], [1, 1]), 0);
});

test("pengenalan memilih yang paling mirip dan menolak yang di bawah batas", () => {
  const people = [
    { id: "1", name: "Sari", samples: [{ embedding: [1, 0] }, { embedding: [0.9, 0.1] }] },
    { id: "2", name: "Budi", samples: [{ embedding: [0, 1] }] },
  ];
  assert.equal(recognize([0.1, 1], people).name, "Budi");
  assert.equal(recognize([1, 0.05], people).name, "Sari");
  assert.equal(recognize([1, 0.05], people).sure, true);
  assert.equal(recognize([-1, -1], people), null);
  assert.equal(recognize(null, people), null);
  assert.equal(recognize([1, 0], []), null);
});

test("kemiripan di zona ragu hanya menjadi dugaan", () => {
  const people = [{ id: "1", name: "Sari", samples: [{ embedding: [1, 0] }] }];
  const at = (score) => identity(recognize([score, Math.sqrt(1 - score * score)], people));
  assert.deepEqual([at(0.6).name, at(0.6).guess], ["Sari", null]);
  assert.deepEqual([at(0.4).name, at(0.4).guess], [null, "Sari"]);
  assert.deepEqual(at(0.2), { name: null, guess: null, score: null });
  assert.equal(decimal(0.4), "0,40");
});

test("kesimpulan perbandingan mengikuti kedua batas", () => {
  assert.deepEqual([0.46, 0.4599, 0.363, 0.3629].map(verdictOf), ["sama", "ragu", "ragu", "berbeda"]);
});

test("contoh dari model lain dilewati, data lama tanpa penanda tetap dikenali", () => {
  const person = (sample) => [{ id: "1", name: "Sari", samples: [sample] }];
  assert.equal(recognize([1, 0], person({ embedding: [1, 0] })).name, "Sari");
  assert.equal(recognize([1, 0], person({ embedding: [1, 0], model: MODEL })).name, "Sari");
  assert.equal(recognize([1, 0], person({ embedding: [1, 0], model: "lain" })), null);
});

test("teks usia, gender, dan catatan", () => {
  assert.equal(ageText({ min: 30, max: 39 }), "30 sampai 39 tahun");
  assert.equal(ageText({ min: 70, max: null }), "70 tahun ke atas");
  assert.equal(genderText({ label: "pria", confidence: 0.99 }), "pria");
  assert.equal(genderText({ label: "wanita", confidence: 0.6 }), "wanita, kurang yakin");
  assert.equal(noteText([]), "");
  assert.match(noteText(["kecil", "menoleh"]), /terlalu kecil dan wajahnya menoleh/);
});

test("menyimpan wajah yang kurang jelas diberi peringatan", () => {
  assert.match(saveHint([]), /orangnya setuju/);
  assert.match(saveHint(["kecil"]), /terlalu kecil.*foto lain/);
});

test("lama waktu ditulis dengan kata", () => {
  assert.deepEqual([0, 45, 60, 3725].map(durationText), ["0 detik", "45 detik", "1 menit", "1 jam 2 menit 5 detik"]);
});

test("ekspresi diurutkan dari yang terbesar", () => {
  assert.deepEqual(topEmotions({ a: 0.1, b: 0.7, c: 0.2 }, 2), [["b", 0.7], ["c", 0.2]]);
});

test("isi CSV aman dibuka di Excel", () => {
  assert.equal(csvCell("=HYPERLINK(1)"), "'=HYPERLINK(1)");
  assert.equal(csvCell("@nama"), "'@nama");
  assert.equal(csvCell(-1.5), "-1.5");
  assert.equal(csvCell('Budi "Bud", S.T.'), '"Budi ""Bud"", S.T."');
  assert.equal(csvCell(null), "");
  assert.equal(toCsv([["a", 1]]), "\ufeffa,1\r\n");
});
