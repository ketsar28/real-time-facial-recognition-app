export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.status = status;
  }
}

async function post(path, form, signal) {
  let response;
  try {
    response = await fetch(path, { method: "POST", body: form, signal });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("Server tidak bisa dihubungi. Periksa koneksi internet, lalu coba lagi.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(body?.error?.message ?? "Ada gangguan di server. Coba lagi.", response.status);
  return body;
}

export function analyze(blob, { mode = "full", embedding = false, signal } = {}) {
  const form = new FormData();
  form.append("file", blob, "foto.jpg");
  return post(`/api/analyze?mode=${mode}&embedding=${embedding}`, form, signal);
}

export function compare(first, second) {
  const form = new FormData();
  form.append("first", first, "pertama.jpg");
  form.append("second", second, "kedua.jpg");
  return post("/api/compare", form);
}
