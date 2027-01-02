import { analyze } from "./api.js";
import { makeBackup, MAX_BYTES, readBackup } from "./backup.js";
import { $, askName, confirmAction, h, openDialog, toast } from "./dom.js";
import { faceThumb } from "./draw.js";
import { download, loadImage, pickFiles, preparePhoto } from "./files.js";
import { noteText } from "./format.js";
import { addSample, onPeople, people, removeEveryone, removePerson, renamePerson, restorePeople } from "./people.js";

function choose(faces) {
  return new Promise((resolve) => {
    let picked = null;
    const dialog = openDialog({
      title: "Wajah siapa yang disimpan?",
      body: h("div", { class: "pick-grid" }, faces.map((face, i) =>
        h("button", { type: "button", "aria-label": `Wajah ${i + 1}`, onclick: () => ((picked = face), dialog.close()) }, h("img", { src: face.thumb, alt: "" })),
      )),
      onclose: () => resolve(picked),
    });
  });
}

/** Tambah orang dari foto. `name` diisi bila menambah contoh untuk orang yang sudah ada. */
export async function addFromPhoto(file, name = null) {
  try {
    toast("Membaca foto");
    const photo = await preparePhoto(file);
    const image = await loadImage(photo.url);
    const { faces } = await analyze(photo.blob, { mode: "detect", embedding: true });
    URL.revokeObjectURL(photo.url);
    if (!faces.length) return toast("Tidak ada wajah di foto itu. Pakai foto yang wajahnya terlihat jelas.");
    for (const face of faces) face.thumb = faceThumb(image, face.box);
    const face = faces.length > 1 ? await choose(faces) : faces[0];
    if (!face) return;
    const answer = name ?? (await askName({
      title: "Siapa ini?", preview: face.thumb, names: people().map((p) => p.name),
      hint: noteText(face.notes) || "Tambahkan dua atau tiga foto berbeda supaya lebih mudah dikenali.",
    }));
    if (!answer) return;
    const { count } = await addSample(answer, face.embedding, face.thumb);
    toast(`${answer} tersimpan dengan ${count} contoh wajah.`);
  } catch (e) {
    toast(e.message);
  }
}

function backup() {
  const date = new Date().toLocaleDateString("sv-SE"); // tahun-bulan-tanggal
  download(new Blob([JSON.stringify(makeBackup(people()))], { type: "application/json" }), `cadangan-wajah-${date}.json`);
  toast("Cadangan diunduh. Isinya data wajah, jadi simpan di tempat yang aman.");
}

export async function restore(file) {
  try {
    if (file.size > MAX_BYTES) throw new Error("Berkas ini terlalu besar untuk sebuah cadangan.");
    const { added, updated } = await restorePeople(readBackup(await file.text()));
    const parts = [added && `${added} orang ditambahkan`, updated && `${updated} orang dilengkapi`].filter(Boolean);
    toast(parts.length ? `Cadangan dipulihkan: ${parts.join(", ")}.` : "Semua orang di cadangan itu sudah ada di sini.");
  } catch (e) {
    toast(e.message);
  }
}

const guard = (fn) => async () => {
  try {
    await fn();
  } catch (e) {
    toast(e.message);
  }
};

function render(list) {
  $("#people-empty").hidden = list.length > 0;
  $("#people-clear").hidden = $("#people-backup").hidden = list.length === 0;
  $("#people-list").replaceChildren(...list.map((person) =>
    h("li", { class: "person" },
      h("div", {}, h("h2", {}, person.name), h("p", { class: "hint" }, `${person.samples.length} contoh wajah`)),
      h("div", { class: "person-photos" }, person.samples.map((s) => h("img", { src: s.thumb, alt: "" }))),
      h("div", { class: "row" },
        h("button", { class: "btn btn-small", type: "button", onclick: () => pickFiles(false, ([f]) => addFromPhoto(f, person.name)) }, "Tambah contoh"),
        h("button", { class: "btn btn-small", type: "button", onclick: guard(async () => {
          const name = await askName({ title: "Ganti nama", value: person.name });
          if (name && name !== person.name) await renamePerson(person.id, name);
        }) }, "Ganti nama"),
        h("button", { class: "btn btn-small", type: "button", onclick: guard(async () => {
          if (await confirmAction({ title: `Hapus ${person.name}?`, text: "Semua contoh wajahnya dihapus dari browser ini dan tidak bisa dikembalikan.", submit: "Hapus" }))
            await removePerson(person.id);
        }) }, "Hapus"))),
  ));
}

export function setup() {
  onPeople(render);
  $("#people-add").addEventListener("click", () => pickFiles(false, ([file]) => addFromPhoto(file)));
  $("#people-backup").addEventListener("click", backup);
  $("#people-restore").addEventListener("click", () => pickFiles(false, ([file]) => restore(file), ".json,application/json"));
  $("#people-clear").addEventListener("click", guard(async () => {
    if (await confirmAction({ title: "Hapus semua wajah?", text: `${people().length} orang akan dihapus dari browser ini dan tidak bisa dikembalikan.`, submit: "Hapus semua" }))
      await removeEveryone();
  }));
}
