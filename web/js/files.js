// Semua cara memasukkan foto: pilih berkas, seret ke mana saja, atau tempel dengan Ctrl+V.
import { $, toast } from "./dom.js";

const MAX_SIDE = 2000;

// Foto dibuat ulang sebagai JPEG di browser sebelum dikirim. Unggahan jadi ringan, arah foto
// sudah benar, dan lokasi GPS yang menempel di foto HP tidak ikut terkirim.
export async function preparePhoto(file) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    throw new Error(`"${file.name || "Berkas"}" bukan foto yang bisa dibuka browser ini.`);
  }
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const blob = await canvasBlob(canvas, 0.92);
  return { name: file.name || "foto-tempelan.jpg", blob, url: URL.createObjectURL(blob), width: canvas.width, height: canvas.height };
}

export const canvasBlob = (canvas, quality) =>
  new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Gambar gagal dibuat."))), "image/jpeg", quality),
  );

export function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Gambar gagal dibuka."));
    image.src = url;
  });
}

/** Foto contoh dari web/img, misalnya "contoh/jessica-meir.webp". */
export async function fetchSample(path) {
  const response = await fetch(`/img/${path}`);
  if (!response.ok) throw new Error("Foto contoh gagal dibuka.");
  const blob = await response.blob();
  return new File([blob], path.split("/").pop(), { type: blob.type });
}

export function pickFiles(multiple, onfiles, accept = "image/*") {
  const input = $("#pemilih");
  input.multiple = multiple;
  input.accept = accept;
  input.value = "";
  input.onchange = () => input.files.length && onfiles([...input.files]);
  input.click();
}

export function download(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

/**
 * `receive(files, target)` dipanggil untuk seretan dan tempelan di halaman mana pun, dan
 * `receiveBackup(file)` untuk berkas cadangan.
 */
export function listenForFiles(receive, receiveBackup) {
  const veil = $("#lepas");
  let depth = 0;
  const hasFiles = (e) => [...(e.dataTransfer?.types ?? [])].includes("Files");
  const images = (list) => [...list].filter((f) => f.type.startsWith("image/"));
  const accept = (list, target) => {
    const files = images(list);
    const backup = [...list].find((f) => /\.json$/i.test(f.name));
    if (backup) return receiveBackup(backup);
    if (files.length) receive(files, target);
    else if (list.length) toast("Yang bisa dipakai hanya foto, misalnya JPG, PNG, atau WebP.");
  };

  addEventListener("dragenter", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth++;
    veil.hidden = false;
  });
  addEventListener("dragover", (e) => hasFiles(e) && e.preventDefault());
  addEventListener("dragleave", (e) => {
    if (hasFiles(e) && --depth <= 0) {
      depth = 0;
      veil.hidden = true;
    }
  });
  addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    veil.hidden = true;
    accept(e.dataTransfer.files, e.target);
  });
  addEventListener("paste", (e) => {
    if (e.target.closest?.("input, textarea") && !e.clipboardData.files.length) return;
    if (!e.clipboardData.files.length) return;
    e.preventDefault();
    accept(e.clipboardData.files, null);
  });
}
