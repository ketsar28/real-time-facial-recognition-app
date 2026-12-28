// Kartu hasil untuk satu wajah, dipakai halaman Kamera dan Foto.
import { h } from "./dom.js";
import { EMOTIONS, ageText, genderText, noteText, percent, topEmotions } from "./format.js";

function moodBar(scores) {
  const parts = Object.entries(scores).filter(([, v]) => v >= 0.01);
  return h(
    "div",
    { class: "mood-bar", "aria-hidden": "true" },
    parts.map(([key, value]) => h("i", { css: { "flex-grow": value, "background-color": EMOTIONS[key].color } })),
  );
}

function moodTable(scores) {
  return h(
    "dl",
    { class: "mood-table" },
    topEmotions(scores, 8).map(([key, value]) =>
      h(
        "div",
        {},
        h("dt", {}, h("i", { class: "swatch", css: { "background-color": EMOTIONS[key].color } }), EMOTIONS[key].label),
        h("dd", {}, percent(value)),
      ),
    ),
  );
}

export function faceCard(face, { number, onsave, onhover, open, ontoggle } = {}) {
  const facts = [face.age && ageText(face.age), face.gender && genderText(face.gender)].filter(Boolean);
  const note = noteText(face.notes ?? []);
  const canSave = onsave && !face.name;
  return h(
    "li",
    { class: "face", data: { face: number }, onmouseenter: () => onhover?.(true), onmouseleave: () => onhover?.(false) },
    h(
      "div",
      { class: "face-head" },
      face.thumb && h("img", { class: "face-thumb", src: face.thumb, alt: "" }),
      h(
        "div",
        { class: "face-title" },
        h("h3", {}, face.name ?? `Wajah ${number}`),
        h("p", {}, facts.length ? facts.join(", ") : "Sedang dibaca"),
      ),
      canSave && h("button", { class: "btn btn-small", type: "button", onclick: onsave }, "Simpan nama"),
    ),
    face.emotion && [
      h(
        "p",
        { class: "mood" },
        h("strong", {}, EMOTIONS[face.emotion.label].label),
        h("span", { class: "num" }, percent(face.emotion.confidence)),
      ),
      moodBar(face.emotion.scores),
      h(
        "details",
        { open: Boolean(open), ontoggle: (e) => ontoggle?.(e.target.open) },
        h("summary", {}, "Semua ekspresi"),
        moodTable(face.emotion.scores),
      ),
    ],
    note && h("p", { class: "hint" }, note),
  );
}
