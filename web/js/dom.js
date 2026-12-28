// Pembuat elemen kecil. Teks selalu dipasang sebagai teks, jadi nama yang diketik pengguna
// tidak pernah dibaca sebagai HTML.
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "class") el.className = value;
    else if (key === "data") Object.assign(el.dataset, value);
    else if (key === "css") for (const [k, v] of Object.entries(value)) el.style.setProperty(k, v);
    else if (key in el && typeof value !== "string") el[key] = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

export const $ = (selector, root = document) => root.querySelector(selector);

let toastTimer;
export function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 4500);
}

// Dialog bersama. Mengembalikan elemen dialog; penutupnya tombol, Esc, atau klik di luar.
export function openDialog({ title, body, wide = false, onclose }) {
  const dialog = h(
    "dialog",
    { class: wide ? "dialog dialog-wide" : "dialog", "aria-label": title },
    h(
      "div",
      { class: "dialog-head" },
      h("h2", {}, title),
      h("button", { class: "btn btn-quiet", type: "button", onclick: () => dialog.close() }, "Tutup"),
    ),
    body,
  );
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) dialog.close();
  });
  dialog.addEventListener("close", () => {
    dialog.remove();
    onclose?.();
  });
  document.body.append(dialog);
  dialog.showModal();
  return dialog;
}

export function askName({ title, value = "", hint, preview, submit = "Simpan", names = [] }) {
  return new Promise((resolve) => {
    let answer = null;
    const input = h("input", {
      id: "nama-orang", class: "input", name: "nama", value, maxlength: "40", required: true,
      autocomplete: "off", list: names.length ? "daftar-nama" : undefined,
    });
    const form = h(
      "form",
      {
        class: "name-form",
        onsubmit: (e) => {
          e.preventDefault();
          answer = input.value.trim().replace(/\s+/g, " ");
          if (answer) dialog.close();
        },
      },
      preview && h("img", { class: "name-preview", src: preview, alt: "Wajah yang akan disimpan" }),
      h(
        "div",
        { class: "name-fields" },
        h("label", { class: "label", for: "nama-orang" }, "Nama"),
        input,
        names.length > 0 && h("datalist", { id: "daftar-nama" }, names.map((n) => h("option", { value: n }))),
        hint && h("p", { class: "hint" }, hint),
        h("button", { class: "btn btn-main", type: "submit" }, submit),
      ),
    );
    const dialog = openDialog({ title, body: form, onclose: () => resolve(answer) });
    input.focus();
    input.select();
  });
}

export function confirmAction({ title, text, submit }) {
  return new Promise((resolve) => {
    let answer = false;
    const dialog = openDialog({
      title,
      body: h(
        "div",
        { class: "stack" },
        h("p", {}, text),
        h(
          "div",
          { class: "row" },
          h("button", { class: "btn btn-danger", type: "button", onclick: () => ((answer = true), dialog.close()) }, submit),
          h("button", { class: "btn", type: "button", onclick: () => dialog.close() }, "Batal"),
        ),
      ),
      onclose: () => resolve(answer),
    });
  });
}
