// Label dan perhitungan kecil yang dipakai di beberapa halaman.
export const EMOTIONS = {
  netral: { label: "Netral", color: "#a3a8a4" },
  senang: { label: "Senang", color: "#f2b21b" },
  kaget: { label: "Kaget", color: "#e8743b" },
  sedih: { label: "Sedih", color: "#4a7cc4" },
  marah: { label: "Marah", color: "#c9423b" },
  jijik: { label: "Jijik", color: "#6c9a45" },
  takut: { label: "Takut", color: "#8a5fad" },
  meremehkan: { label: "Meremehkan", color: "#2f9aa0" },
};

export const MATCH = 0.46;
export const MAYBE = 0.363;
export const MODEL = "sface-2021dec"; // sidik wajah dari model lain tidak bisa dibandingkan
const SURE_GENDER = 0.75;

export const percent = (value) => `${Math.round(value * 100)}%`;
export const ageText = (age) => (age.max === null ? "70 tahun ke atas" : `${age.min} sampai ${age.max} tahun`);
export const ageShort = (age) => (age.max === null ? "70+ th" : `${age.min}-${age.max} th`);

export function genderText(gender) {
  const label = gender.label === "pria" ? "pria" : "wanita";
  return gender.confidence < SURE_GENDER ? `${label}, kurang yakin` : label;
}

export function noteText(notes) {
  const text = { kecil: "wajahnya terlalu kecil", menoleh: "wajahnya menoleh" };
  return notes.length ? `Hasil bisa meleset karena ${notes.map((n) => text[n]).join(" dan ")}.` : "";
}

/** Keterangan di jendela "Simpan nama". Contoh yang kurang jelas membuat orangnya sulit dikenali. */
export const saveHint = (notes = []) =>
  notes.length
    ? `${noteText(notes).replace("Hasil", "Pengenalan")} Lebih baik pakai foto lain yang lebih jelas.`
    : "Disimpan di browser ini saja. Pastikan orangnya setuju.";

export const topEmotions = (scores, count = 3) =>
  Object.entries(scores)
    .sort((a, b) => b[1] - a[1])
    .slice(0, count);

export function similarity(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return na && nb ? dot / Math.sqrt(na * nb) : 0;
}

// Cari orang tersimpan yang paling mirip. `sure` bernilai false bila kemiripannya belum cukup
// untuk menyebut namanya dengan pasti. Di bawah MAYBE dianggap tidak dikenal.
export function recognize(embedding, people) {
  if (!embedding) return null;
  let best = null;
  for (const person of people) {
    for (const sample of person.samples) {
      if ((sample.model ?? MODEL) !== MODEL) continue;
      const score = similarity(embedding, sample.embedding);
      if (!best || score > best.score) best = { id: person.id, name: person.name, score };
    }
  }
  return best && best.score >= MAYBE ? { ...best, sure: best.score >= MATCH } : null;
}

/** Nama yang pasti, atau nama yang masih dugaan, beserta kemiripannya. */
export const identity = (match) => ({
  name: match?.sure ? match.name : null, guess: match && !match.sure ? match.name : null, score: match?.score ?? null,
});

/** Kesimpulan dari satu nilai kemiripan, sama dengan yang dipakai /api/compare. */
export const verdictOf = (score) => (score >= MATCH ? "sama" : score >= MAYBE ? "ragu" : "berbeda");

export function durationText(seconds) {
  const parts = [[Math.floor(seconds / 3600), "jam"], [Math.floor(seconds / 60) % 60, "menit"], [seconds % 60, "detik"]];
  return parts.filter(([n]) => n).map(([n, unit]) => `${n} ${unit}`).join(" ") || "0 detik";
}

export const decimal = (value) => value.toFixed(2).replace(".", ",");

// Sel yang diawali =, +, - atau @ bisa dijalankan Excel sebagai rumus, jadi diberi petik.
export function csvCell(value) {
  let text = value === null || value === undefined ? "" : String(value);
  if (/^[=+\-@\t\r]/.test(text) && !/^-?\d+(\.\d+)?$/.test(text)) text = `'${text}`;
  return /[",\n\r;]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

export const toCsv = (rows) => "\ufeff" + rows.map((r) => r.map(csvCell).join(",")).join("\r\n") + "\r\n";
