# Teknologi

Semua yang dipakai aplikasi ini, versinya, dan alasannya. Versi paket Python dikunci di `requirements.txt` dan `requirements-dev.txt`. Kalau salah satunya berubah, perbarui juga halaman ini.

- [Ringkasan](#ringkasan)
- [Server](#server)
- [Model pembaca wajah](#model-pembaca-wajah)
- [Antarmuka](#antarmuka)
- [Penyimpanan](#penyimpanan)
- [Pengujian dan mutu kode](#pengujian-dan-mutu-kode)
- [Rilis dan server](#rilis-dan-server)
- [Yang sengaja tidak dipakai](#yang-sengaja-tidak-dipakai)
- [Menambah atau mengganti teknologi](#menambah-atau-mengganti-teknologi)

## Ringkasan

| Bagian | Teknologi |
| --- | --- |
| Bahasa | Python 3.11, JavaScript (modul ES), HTML, CSS |
| Server dan API | FastAPI, Uvicorn, Pydantic |
| Pengolahan gambar | OpenCV, Pillow, NumPy |
| Menjalankan model | ONNX Runtime dan OpenCV, di CPU |
| Model | YuNet, FairFace, FER+, SFace |
| Antarmuka | Tanpa framework dan tanpa proses build |
| Penyimpanan | IndexedDB dan `localStorage` di browser. Tidak ada database di server |
| Test | pytest, Playwright, test runner Node.js |
| Rilis | Docker, GitHub Actions, GitHub Container Registry, nginx, Certbot, fail2ban |

## Server

| Paket | Versi | Dipakai untuk | Lisensi |
| --- | --- | --- | --- |
| [FastAPI](https://fastapi.tiangolo.com) | 0.169.1 | Alamat API, pemeriksaan isian, dan halaman `/api/docs` | MIT |
| [Uvicorn](https://www.uvicorn.org) | 0.58.0 | Menjalankan FastAPI | BSD-3 |
| [python-multipart](https://github.com/Kludex/python-multipart) | 0.0.37 | Membaca foto yang dikirim lewat formulir | Apache-2.0 |
| [OpenCV](https://opencv.org) (`opencv-python-headless`) | 5.1.0.95 | Menjalankan YuNet dan SFace, meluruskan dan memotong wajah | Apache-2.0 |
| [ONNX Runtime](https://onnxruntime.ai) | 1.32.0 | Menjalankan FairFace dan FER+ | MIT |
| [Pillow](https://python-pillow.org) | 13.0.0 | Membuka foto dengan aman dan membetulkan arahnya | MIT-CMU |
| [NumPy](https://numpy.org) | 2.4.6 | Perhitungan angka dan gambar | BSD-3 |

Pydantic dan Starlette ikut terpasang bersama FastAPI. Pydantic menentukan bentuk jawaban di `app/schemas.py`, dan Starlette menyediakan kompresi GZip serta pengiriman berkas antarmuka.

Pengunduh model, antrean, dan pengaturan memakai pustaka bawaan Python, tanpa paket tambahan.

## Model pembaca wajah

Diunduh sekali, sekitar 160 MB, dan dicocokkan dengan SHA-256 di `app/models.py`.

| Model | Berkas | Ukuran | Tugas | Dijalankan oleh | Lisensi |
| --- | --- | --- | --- | --- | --- |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | `face_detection_yunet_2023mar.onnx` | 0,2 MB | Letak wajah dan lima titik wajah | OpenCV | MIT |
| [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | `face_recognition_sface_2021dec.onnx` | 39 MB | Wajah menjadi 128 angka | OpenCV | Apache-2.0 |
| [FairFace](https://github.com/yakhyo/fairface-onnx) | `fairface.onnx` | 85 MB | Rentang usia dan gender | ONNX Runtime | CC BY 4.0 |
| [FER+](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus) | `emotion-ferplus-8.onnx` | 35 MB | Delapan ekspresi | ONNX Runtime | MIT |

Semua berjalan di CPU, jadi server tidak memerlukan kartu grafis. Cara memberi masukan ke tiap model ada di [pengetahuan.md](konteks/pengetahuan.md#masukan-tiap-model).

## Antarmuka

Berkas di `web/` langsung dibaca browser. Tidak ada React, Tailwind, npm, maupun langkah build.

| Kemampuan bawaan browser | Dipakai untuk | Letak |
| --- | --- | --- |
| `getUserMedia`, `enumerateDevices` | Menyalakan dan mengganti kamera | `camera.js` |
| Canvas 2D | Bingkai wajah, sapuan, adegan beranda, gambar unduhan | `draw.js`, `hero.js`, `story.js` |
| `fetch`, `AbortController` | Mengirim gambar dan membatalkannya | `api.js`, `camera.js` |
| `createImageBitmap` | Membuka foto dan membetulkan arahnya | `files.js` |
| Seret dan tempel | Memasukkan foto dari mana saja di halaman | `files.js` |
| View Transitions | Peralihan halaman dan tema | `motion.js` |
| Web Animations, CSS `@keyframes`, `@property` | Gerakan kartu, menu, dan bingkai | `motion.js`, `cards.js`, `app.css` |
| `IntersectionObserver`, `ResizeObserver` | Memulai gerakan saat terlihat dan menyesuaikan ukuran | `motion.js`, `hero.js`, `story.js`, `touch.js` |
| Pointer Events, `touch-action` | Geseran jari ke samping tanpa mengganggu gulir | `touch.js`, `app.css` |
| Media query `hover` dan `pointer` | Membedakan layar sentuh dan kursor | `touch.js`, `app.css` |
| `<dialog>` | Jendela nama, konfirmasi, dan perbesar foto | `dom.js` |
| Fullscreen | Kamera layar penuh | `camera.js` |
| History | Alamat tiap halaman dan tombol kembali | `main.js` |
| Service Worker, Web App Manifest | Dipasang di layar utama, dan terbuka tanpa internet | `sw.js`, `manifest.json` |
| `navigator.storage.persist` | Meminta browser tidak menghapus wajah tersimpan | `people.js` |

Font [Hanken Grotesk](https://github.com/marcologous/hanken-grotesk) (lisensi OFL) disimpan di `web/fonts/`, berukuran 35 KB. Seluruh HTML, CSS, dan JavaScript berukuran sekitar 150 KB sebelum dikompresi. Gambar tampilan memakai WebP. Foto contoh utuh baru diunduh saat dipilih, dan galerinya memakai versi kecil. Berkas JPG di `web/img/` hanya dipakai saat foto contoh lama dianalisis dan untuk pratinjau tautan.

**Dokumentasi API:** [Swagger UI](https://github.com/swagger-api/swagger-ui) 5.36.0 (Apache-2.0) dari jsDelivr, hanya di `/api/docs`. Versi dan sidik berkasnya dikunci di `app/main.py`.

**Mesin pencari:** judul, keterangan, `canonical`, Open Graph, peta situs, dan data terstruktur [schema.org](https://schema.org/WebApplication). Semuanya diatur di `app/pages.py` dan `web/index.html`.

**Browser:** dari kemampuan yang dipakai, perkiraan versi paling lama adalah Chrome 108, Safari 16, dan Firefox 112. Yang benar-benar diuji baru Chrome. Browser tanpa View Transitions tetap bisa dipakai, hanya peralihannya langsung.

**Ukuran layar:** dari 320 piksel sampai layar lebar, termasuk HP yang dimiringkan. Batasnya dijelaskan di [tampilan.md](konteks/tampilan.md#ukuran-layar).

## Penyimpanan

| Tempat | Isi |
| --- | --- |
| IndexedDB `kenali-wajah` | Nama, foto kecil, dan 128 angka wajah tersimpan |
| `localStorage` kunci `tema` | Pilihan tema terang atau gelap |
| Server | Tidak menyimpan apa pun |

## Pengujian dan mutu kode

| Alat | Versi | Dipakai untuk |
| --- | --- | --- |
| [pytest](https://docs.pytest.org) | 9.2.0 | Unit test dan test API |
| [pytest-cov](https://pytest-cov.readthedocs.io) | 7.1.0 | Mengukur bagian kode yang sudah diuji |
| [HTTPX](https://www.python-httpx.org) | 0.29.0 | Dipakai FastAPI untuk memanggil API di dalam test |
| [Playwright](https://playwright.dev/python) | 1.66.1 | Test antarmuka di Google Chrome dengan kamera tiruan |
| [Ruff](https://docs.astral.sh/ruff) | 0.17.8 | Gaya kode dan pemeriksaan keamanan dasar |
| [pip-audit](https://github.com/pypa/pip-audit) | 2.10.1 | Mencari celah keamanan yang sudah diketahui di paket Python |
| Test runner Node.js | Node.js 22 | Test JavaScript, tanpa paket npm |

## Rilis dan server

| Teknologi | Dipakai untuk | Letak |
| --- | --- | --- |
| Docker, `python:3.11-slim` | Membungkus aplikasi beserta modelnya | `Dockerfile` |
| Docker Compose | Menjalankan di komputer dan di VPS | `compose.yaml`, `infra/compose.yaml` |
| GitHub Actions | Pemeriksaan setiap push dan pembuatan image setiap rilis | `.github/workflows/` |
| GitHub Container Registry | Menyimpan image tiap versi | `ghcr.io/ketsar28/kenali-wajah` |
| nginx | Meneruskan pengunjung ke aplikasi, membatasi jumlah permintaan, dan memutus pemindai | `infra/nginx.contoh.conf` |
| fail2ban | Memblokir alamat yang berulang kali memindai | `infra/fail2ban/` |
| Certbot, Let's Encrypt | Sertifikat https | [PANDUAN bagian 7](PANDUAN.md#7-deploy) |
| VPS Linux | Tempat aplikasi berjalan, bersama aplikasi lain milik pemilik | |

Action yang dipakai: `checkout@v4`, `setup-python@v5`, `setup-node@v4`, dan `cache@v4`.

## Yang sengaja tidak dipakai

| Teknologi | Alasan |
| --- | --- |
| Streamlit dan Streamlit-WebRTC | Dipakai versi pertama. Kamera langsungnya tidak berjalan di hosting |
| Haar Cascade dan model Caffe | Tidak lagi didukung OpenCV 5 |
| React, Tailwind, dan sejenisnya | Halamannya sedikit, dan proyek cukup dijalankan dengan Python |
| Library animasi | Kemampuan bawaan browser sudah cukup |
| Database dan login | Server tidak menyimpan data pengguna |
| TensorFlow dan PyTorch | ONNX Runtime jauh lebih ringan untuk sekadar menjalankan model |

## Menambah atau mengganti teknologi

1. Pastikan memang perlu, dan lisensinya terbuka.
2. Kunci versinya di berkas `requirements` yang sesuai.
3. Jalankan semua test.
4. Perbarui halaman ini, tabel teknologi di [README](../README.md#teknologi), dan [arsitektur.md](arsitektur.md) bila alurnya berubah.
