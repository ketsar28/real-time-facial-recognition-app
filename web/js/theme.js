// Dimuat sebelum halaman digambar supaya tema gelap tidak berkedip putih.
(() => {
  let saved = null;
  try {
    saved = localStorage.getItem("tema");
  } catch {}
  const dark = saved ? saved === "gelap" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "gelap" : "terang";
})();
