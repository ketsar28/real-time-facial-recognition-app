// Kartu hasil untuk satu wajah, dipakai halaman Kamera dan Foto.
import { h } from "./dom.js";
import { EMOTIONS, ageText, decimal, genderText, noteText, percent, topEmotions } from "./format.js";
import { calm } from "./motion.js";

// Batang bergeser dari nilai sebelumnya. Kartu baru tumbuh dari kosong lewat CSS.
export function moodBar(scores, from) {
  const parts = Object.entries(scores).filter(([, v]) => v >= 0.01);
  return h(
    "div",
    { class: "mood-bar", "aria-hidden": "true" },
    parts.map(([key, value]) => {
      const part = h("i", { css: { "flex-grow": value, "background-color": EMOTIONS[key].color } });
      if (from && !calm()) part.animate([{ flexGrow: from[key] ?? 0 }, { flexGrow: value }], { duration: 500, easing: "ease-out" });
      return part;
    }),
  );
}

export function moodTable(scores) {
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

/** `enter` diisi urutan kartu bila kartunya baru muncul, dan `from` diisi ekspresi sebelumnya. */
export function faceCard(face, { number, onsave, onhover, open, ontoggle, enter, from } = {}) {
  const facts = [face.age && ageText(face.age), face.gender && genderText(face.gender)].filter(Boolean);
  const note = noteText(face.notes ?? []);
  const canSave = onsave && !face.name;
  return h(
    "li",
    { class: enter === undefined ? "face" : "face enter", css: { "--i": enter ?? 0 }, data: { face: number }, onmouseenter: () => onhover?.(true), onmouseleave: () => onhover?.(false) },
    h(
      "div",
      { class: "face-head" },
      face.thumb && h("img", { class: "face-thumb", src: face.thumb, alt: "" }),
      h(
        "div",
        { class: "face-title" },
        h("h3", {}, face.name ?? `Wajah ${number}`),
        h("p", {}, facts.length ? facts.join(", ") : "Sedang dibaca"),
        face.score && h("p", {}, face.name ? `Kemiripan ${decimal(face.score)}` : `Mungkin ${face.guess}, kemiripan ${decimal(face.score)}`),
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
      moodBar(face.emotion.scores, from),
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
