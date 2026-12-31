import assert from "node:assert/strict";
import { test } from "node:test";
import { EmotionLog, Tracker, closeness } from "../../web/js/tracker.js";

const box = (x, y = 100, size = 100) => ({ x, y, width: size, height: size });
const seen = (...boxes) => boxes.map((b) => ({ box: b, notes: [] }));
const moods = (senang) => ({ label: senang > 0.5 ? "senang" : "netral", confidence: Math.max(senang, 1 - senang), scores: { senang, netral: 1 - senang } });

test("kedekatan kotak", () => {
  assert.equal(closeness(box(0), box(0)), 1);
  assert.equal(closeness(box(0), box(100)), 0);
  assert.ok(closeness(box(0), box(40)) > closeness(box(0), box(70)));
  assert.equal(closeness(box(0), box(30, 130, 40)), 0, "ukuran terlalu berbeda bukan orang yang sama");
});

test("wajah yang bergerak tetap satu orang", () => {
  const tracker = new Tracker();
  for (let i = 0; i < 20; i++) tracker.update(seen(box(i * 45)), i * 80);
  assert.equal(tracker.tracks.length, 1);
  assert.equal(tracker.tracks[0].id, 1);
});

test("gerakan cepat tidak menambah jumlah wajah karena letaknya diperkirakan", () => {
  const tracker = new Tracker();
  const positions = [0, 60, 130, 210, 300, 400, 510, 630];
  positions.forEach((x, i) => tracker.update(seen(box(x)), i * 80));
  assert.equal(tracker.visible().length, 1);
});

test("dua orang berdekatan tidak tertukar", () => {
  const tracker = new Tracker();
  tracker.update(seen(box(0), box(120)), 0);
  tracker.update(seen(box(130), box(10)), 80);
  assert.deepEqual(tracker.tracks.map((t) => t.target.x), [10, 130]);
});

test("wajah yang terlewat sebentar kembali dengan nomor yang sama, lalu dilupakan", () => {
  const tracker = new Tracker();
  tracker.update(seen(box(0)), 0);
  tracker.update([], 400);
  assert.equal(tracker.visible().length, 0);
  tracker.update(seen(box(5)), 600);
  assert.equal(tracker.visible()[0].id, 1);
  tracker.update([], 2000);
  tracker.update(seen(box(5)), 2100);
  assert.equal(tracker.visible()[0].id, 2);
});

test("ciri yang datang terlambat dipasang ke orang yang benar", () => {
  const tracker = new Tracker();
  tracker.update(seen(box(0), box(300)), 0);
  const before = tracker.snapshot();
  // Selama server membaca, keduanya bergeser sampai menempati letak orang lain.
  for (let i = 1; i <= 6; i++) tracker.update(seen(box(i * 50), box(300 + i * 50)), i * 80);
  tracker.describe([{ box: box(300), emotion: moods(0.9) }, { box: box(0), emotion: moods(0.1) }], before);
  assert.deepEqual(tracker.tracks.map((t) => t.emotion.label), ["netral", "senang"]);
});

test("satu bacaan yang meleset tidak mengubah usia, gender, dan nama", () => {
  const tracker = new Tracker();
  tracker.update(seen(box(0)), 0);
  const read = (label, gender, name) =>
    tracker.describe([{
      box: box(0), emotion: moods(0.9), age: { label, confidence: 0.6 }, gender: { label: gender, confidence: 0.9 },
      embedding: [1], match: name ? { name, score: 0.6, sure: true } : null,
    }], tracker.snapshot());
  for (let i = 0; i < 4; i++) read("30-39", "wanita", "Sari");
  read("50-59", "pria", null);
  const [track] = tracker.tracks;
  assert.equal(track.age.label, "30-39");
  assert.equal(track.gender.label, "wanita");
  assert.equal(track.name, "Sari");
});

test("orang yang tidak dikenal tidak diberi nama", () => {
  const tracker = new Tracker();
  tracker.update(seen(box(0)), 0);
  tracker.describe([{ box: box(0), embedding: [1], match: null }], tracker.snapshot());
  assert.equal(tracker.tracks[0].name, null);
});

test("kotak di layar mengejar letak wajah tanpa melewati batas perkiraan", () => {
  const tracker = new Tracker();
  tracker.update(seen(box(0)), 0);
  tracker.update(seen(box(50)), 100);
  for (let i = 0; i < 60; i++) tracker.animate(16, 100);
  assert.ok(Math.abs(tracker.tracks[0].box.x - 50) < 0.5);
  for (let i = 0; i < 60; i++) tracker.animate(16, 10_000);
  assert.ok(tracker.tracks[0].box.x < 50 + 0.5 * 250 + 1);
});

test("wajah terbesar menjadi yang utama", () => {
  const tracker = new Tracker();
  assert.equal(tracker.largest(), null);
  tracker.update(seen(box(0, 0, 50), box(300, 0, 120)), 0);
  assert.equal(tracker.largest().target.width, 120);
});

test("riwayat ekspresi mencatat satu titik per detik dan membuang yang lama", () => {
  const log = new EmotionLog(3);
  assert.equal(log.summary(), null);
  assert.equal(log.add("senang", 0), true);
  assert.equal(log.add("sedih", 500), false);
  log.add(null, 1000);
  log.add("senang", 2000);
  log.add("netral", 3000);
  assert.deepEqual(log.ticks, [null, "senang", "netral"]);
  assert.deepEqual(log.summary(), { label: "senang", share: 2 / 3, seconds: 3 });
});

test("titik wajah ikut bergeser bersama kotaknya", () => {
  const tracker = new Tracker();
  const box = { x: 100, y: 50, width: 40, height: 80 };
  tracker.update([{ box, notes: [], landmarks: [[110, 70], [130, 70]] }], 0);
  assert.deepEqual(tracker.visible()[0].points, [[0.25, 0.25], [0.75, 0.25]]);
  tracker.update([{ box: { ...box, x: 104 }, notes: [], landmarks: [[114, 70], [134, 70]] }], 100);
  assert.deepEqual(tracker.visible()[0].points, [[0.25, 0.25], [0.75, 0.25]]);
});

test("ringkasan sesi mencatat lama, jumlah wajah terbanyak, dan pembagian ekspresi", () => {
  const log = new EmotionLog(2);
  assert.equal(log.report(), null);
  log.add(null, 1000, 0);
  log.add("senang", 2000, 3);
  log.add("senang", 3000, 1);
  log.add("netral", 4100, 1);
  const report = log.report();
  assert.equal(report.seconds, 3);
  assert.equal(report.most, 3);
  assert.deepEqual(report.shares, { senang: 2 / 3, netral: 1 / 3 });
  assert.deepEqual(report.history.at(-1), [3, 1, "netral"]);
  assert.equal(log.ticks.length, 2);
  log.reset();
  assert.equal(log.report(), null);
});
