// Menjaga identitas wajah dari satu gambar kamera ke gambar berikutnya.
//
// Server membalas beberapa kali per detik tanpa ingat apa pun. Di sini hasilnya disambung:
// `update` mengikuti letak wajah dan dipanggil sesering mungkin, sedangkan `describe` memasang
// usia, gender, ekspresi, dan nama yang datang lebih lambat. Nilainya dirata-rata supaya
// tulisan di layar tidak berkedip.
const KEEP_MS = 900; // masih diingat, supaya wajah yang terlewat sebentar tidak dihitung baru
const SHOW_MS = 350; // lebih lama dari ini tidak ditampilkan lagi
const BLEND = 0.45;

/** Seberapa cocok dua kotak, 0 bila pusatnya berjauhan lebih dari satu ukuran wajah. */
export function closeness(a, b) {
  const size = (a.width + a.height + b.width + b.height) / 4;
  const dx = a.x + a.width / 2 - b.x - b.width / 2;
  const dy = a.y + a.height / 2 - b.y - b.height / 2;
  const ratio = Math.min(a.width / b.width, b.width / a.width);
  return ratio < 0.5 ? 0 : Math.max(0, 1 - Math.hypot(dx, dy) / size);
}

function pairUp(items, faces, boxOf) {
  const pairs = [];
  for (const item of items)
    for (const face of faces) {
      const score = closeness(boxOf(item), face.box);
      if (score > 0) pairs.push({ item, face, score });
    }
  pairs.sort((a, b) => b.score - a.score);
  const used = new Set();
  return pairs.filter(({ item, face }) => {
    if (used.has(item) || used.has(face)) return false;
    used.add(item).add(face);
    return true;
  });
}

const mix = (from, to, k) => from + (to - from) * k;
// Titik wajah disimpan sebagai bagian dari kotaknya, jadi ikut bergeser bersama kotak.
const relative = ({ box, landmarks }) => landmarks?.map(([x, y]) => [(x - box.x) / box.width, (y - box.y) / box.height]);
const best = (votes) => Object.entries(votes).reduce((a, b) => (b[1] > a[1] ? b : a));

function vote(votes, label, weight) {
  for (const key of Object.keys(votes)) votes[key] *= 1 - BLEND / 2;
  votes[label] = (votes[label] ?? 0) + weight;
}

// Perkiraan letak wajah sekarang, dari letak dan kecepatan terakhir.
function predict({ target, vx, vy, seen }, now) {
  const dt = Math.max(0, Math.min(250, now - seen));
  return { ...target, x: target.x + vx * dt, y: target.y + vy * dt };
}

export class Tracker {
  constructor() {
    this.reset();
  }

  reset() {
    this.tracks = [];
    this.nextId = 1;
    this.now = 0;
  }

  /** Perbarui letak wajah. `now` adalah saat gambarnya diambil, dalam milidetik. */
  update(faces, now) {
    const pairs = pairUp(this.tracks, faces, (t) => predict(t, now));
    for (const { item: track, face } of pairs) {
      const dt = Math.max(1, now - track.seen);
      track.vx = mix(track.vx, (face.box.x - track.target.x) / dt, 0.5);
      track.vy = mix(track.vy, (face.box.y - track.target.y) / dt, 0.5);
      track.target = { ...face.box };
      track.points = relative(face);
      track.notes = face.notes;
      track.seen = now;
    }
    const known = new Set(pairs.map((p) => p.face));
    for (const face of faces) {
      if (known.has(face)) continue;
      this.tracks.push({
        id: this.nextId++, box: { ...face.box }, target: { ...face.box }, vx: 0, vy: 0,
        points: relative(face), notes: face.notes, seen: now, ages: {}, ageInfo: {}, names: {},
      });
    }
    this.tracks = this.tracks.filter((t) => now - t.seen <= KEEP_MS);
    this.now = now;
  }

  /** Letak semua wajah saat gambar diambil, untuk dicocokkan dengan jawaban yang datang belakangan. */
  snapshot() {
    return this.visible().map((track) => ({ track, box: { ...track.target } }));
  }

  /** Pasang ciri wajah ke orang yang tepat, walaupun orangnya sudah bergeser. */
  describe(faces, snapshot) {
    for (const { item, face } of pairUp(snapshot, faces, (s) => s.box)) this.#merge(item.track, face);
  }

  visible() {
    return this.tracks.filter((t) => this.now - t.seen <= SHOW_MS);
  }

  #merge(track, face) {
    if (face.age) {
      vote(track.ages, face.age.label, face.age.confidence);
      track.ageInfo[face.age.label] = face.age;
      track.age = track.ageInfo[best(track.ages)[0]];
    }
    if (face.gender) {
      const woman = face.gender.label === "wanita" ? face.gender.confidence : 1 - face.gender.confidence;
      track.woman = track.woman === undefined ? woman : mix(track.woman, woman, BLEND);
      const isWoman = track.woman >= 0.5;
      track.gender = { label: isWoman ? "wanita" : "pria", confidence: isWoman ? track.woman : 1 - track.woman };
    }
    if (face.emotion) {
      const before = track.emotion?.scores;
      const scores = {};
      for (const [key, value] of Object.entries(face.emotion.scores))
        scores[key] = before ? mix(before[key], value, BLEND) : value;
      const [label, confidence] = best(scores);
      track.emotion = { label, confidence, scores };
    }
    if (face.embedding) {
      track.embedding = face.embedding;
      // Nama yang masih dugaan ikut dipilih sebagai pilihan tersendiri, ditandai "?".
      const { match } = face;
      vote(track.names, match ? `${match.sure ? "=" : "?"}${match.name}` : "", match?.score ?? 0.4);
      const [winner] = best(track.names);
      const name = winner.slice(1);
      if (match && match.name === name) track.score = track.score && track.known === name ? mix(track.score, match.score, BLEND) : match.score;
      if (!name) track.score = null;
      track.known = name;
      track.name = winner[0] === "=" ? name : null;
      track.guess = winner[0] === "?" ? name : null;
    }
  }

  /**
   * Geser kotak yang tampil ke letak wajah saat ini. Dipanggil setiap layar digambar.
   * Jawaban server selalu sedikit terlambat, jadi yang dikejar adalah letak perkiraannya.
   */
  animate(elapsed, now) {
    const k = 1 - Math.exp(-elapsed / 45);
    for (const track of this.tracks) {
      const goal = predict(track, now);
      for (const key of ["x", "y", "width", "height"]) track.box[key] = mix(track.box[key], goal[key], k);
    }
  }

  largest() {
    return this.visible().reduce(
      (a, t) => (!a || t.target.width * t.target.height > a.target.width * a.target.height ? t : a),
      null,
    );
  }
}

const HISTORY = 4 * 3600; // paling lama empat jam, supaya memorinya tidak terus bertambah

/** Satu titik per detik: `limit` detik terakhir untuk grafik, dan seluruh sesi untuk ringkasan. */
export class EmotionLog {
  constructor(limit = 60) {
    this.limit = limit;
    this.reset();
  }

  reset() {
    this.ticks = [];
    this.totals = {};
    this.history = []; // [detik, jumlah wajah, ekspresi wajah terbesar]
    this.first = null;
    this.count = 0;
    this.last = -Infinity;
  }

  add(label, now, faces = label ? 1 : 0) {
    if (now - this.last < 1000) return false;
    this.last = now;
    this.first ??= now;
    if (this.history.length < HISTORY) this.history.push([Math.round((now - this.first) / 1000), faces, label]);
    this.ticks.push(label);
    if (this.ticks.length > this.limit) this.ticks.shift();
    if (label) {
      this.totals[label] = (this.totals[label] ?? 0) + 1;
      this.count++;
    }
    return true;
  }

  /** Ringkasan seluruh sesi, atau null bila belum ada wajah yang terbaca. */
  report() {
    if (!this.count) return null;
    return {
      seconds: Math.max(1, Math.round((this.last - this.first) / 1000)),
      most: Math.max(...this.history.map(([, faces]) => faces)),
      shares: Object.fromEntries(Object.entries(this.totals).map(([key, total]) => [key, total / this.count])),
      history: this.history,
    };
  }

  summary() {
    if (!this.count) return null;
    const [label, total] = best(this.totals);
    return { label, share: total / this.count, seconds: this.count };
  }
}
