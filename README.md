# Kenali Wajah

Aplikasi web yang membaca wajah langsung dari kamera atau foto: letak wajah, perkiraan usia dan gender, ekspresi, serta nama orang yang sudah disimpan. Semua fitur juga tersedia lewat REST API.

![Beranda: foto layar penuh dengan bingkai yang berpindah antar wajah](docs/gambar/beranda.webp)

**Coba langsung:** <https://visage.ketsarali.my.id>

**Pertama kali menjalankan proyek ini?** Ikuti [panduan lengkap](docs/PANDUAN.md): pasang alat, jalankan, Docker, deploy, sampai mengatasi masalah.

## Menjalankan di komputer

Perlu Python 3.11 atau lebih baru.

```bash
git clone https://github.com/ketsar28/real-time-facial-recognition-app.git
cd real-time-facial-recognition-app
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS dan Linux
pip install -r requirements.txt
python -m app
```

Buka <http://localhost:8000>. Saat pertama kali dijalankan, empat model (sekitar 160 MB) diunduh otomatis.

Lebih suka Docker? Cukup `docker compose up --build`.

## Yang baru

Versi terbaru **2.3.2** (2 Januari 2027):

- Pemindai yang mencari celah langsung diputus dan alamatnya diblokir. Rinciannya di [keamanan](docs/keamanan.md#kalau-ada-yang-mencoba-membobol).
- Animasi di HP sekarang setara dengan di laptop: geser foto pembuka dari wajah ke wajah, geser untuk pindah foto, dan wajah yang sedang dibaca ikut disorot.
- Tahun hak cipta di kaki halaman berganti sendiri setiap tahun.

Perubahan di versi sebelumnya ada di [riwayat versi](docs/riwayat-versi.md).

## Fitur

| Halaman | Isi |
| --- | --- |
| **Kamera** | Pelacakan banyak wajah sekaligus, usia, gender, ekspresi, dan nama. Ada grafik ekspresi 60 detik terakhir, ambil foto, ganti kamera, dan layar penuh. Setelah kamera dimatikan, ringkasan sesinya bisa dilihat dan diunduh |
| **Foto** | Sampai 20 foto sekaligus. Pilih, seret ke mana saja, atau tempel dengan Ctrl + V. Foto bisa diperbesar, diganti, dan dihapus. Hasilnya bisa diunduh sebagai gambar atau CSV. **Samarkan wajah** menutup wajah yang dipilih sebelum fotonya dibagikan, dan saringan menampilkan foto yang memuat satu orang saja. Ada 21 foto contoh: 16 wajah laki-laki dan perempuan, serta 5 foto bersama |
| **Bandingkan** | Memeriksa apakah dua foto menampilkan orang yang sama, lengkap dengan nilai kemiripannya. Untuk foto kelompok, wajahnya bisa dipilih. Ada sembilan pasangan contoh, termasuk saudara kembar dan orang yang sama dengan jarak 23 tahun |
| **Tersimpan** | Daftar orang yang dikenali. Satu orang bisa punya sampai lima contoh wajah. Datanya hanya ada di browser, dan bisa dicadangkan lalu dipulihkan di perangkat lain |
| **Tentang** | Cara kerja, batas akurasi, privasi, dan pertanyaan yang sering muncul |

Nama yang belum pasti ditulis "Mungkin ..." beserta nilai kemiripannya. Aplikasi ini bisa dipasang di layar utama HP, dan tampilannya tetap terbuka tanpa internet.

Beranda dibuka dengan foto layar penuh yang wajahnya bisa ditunjuk atau diketuk, lalu adegan gulir yang memperlihatkan bagaimana satu wajah dicari, diluruskan, dibaca, dan dikenali. Saat foto atau kamera dibaca, bingkainya mengunci ke wajah satu per satu. Semua gerakan mati bila pengguna memilih "kurangi gerakan" di perangkatnya.

Di HP, gerakannya mengikuti jari dan gulir. Foto pembuka bisa digeser dari wajah ke wajah, foto contoh di tengah layar ikut bergerak, dan foto hasil tetap terlihat di atas sambil menandai wajah yang sedang Anda baca. Kalau ada beberapa foto, geser ke samping untuk berpindah.

Tampilan menyesuaikan HP, tablet, dan laptop, punya tema terang dan gelap, dan bisa dipakai dengan keyboard.

| Adegan gulir di beranda | Kamera |
| --- | --- |
| ![Dua foto orang yang sama dicocokkan](docs/gambar/adegan.webp) | ![Kamera menyala dan tujuh wajah terbaca](docs/gambar/kamera.webp) |

| Foto | Bandingkan |
| --- | --- |
| ![Hasil analisis foto kelompok](docs/gambar/foto.webp) | ![Hasil perbandingan dua foto](docs/gambar/bandingkan.webp) |

## Teknologi

| Bagian | Yang dipakai |
| --- | --- |
| Server dan API | Python 3.11, FastAPI, Uvicorn |
| Pengolahan gambar | OpenCV 5, Pillow, NumPy, ONNX Runtime |
| Antarmuka | HTML, CSS, dan JavaScript tanpa framework dan tanpa proses build |
| Penyimpanan wajah | IndexedDB di browser pengguna |
| Test | pytest, Playwright, test runner bawaan Node.js |
| Rilis | Docker, GitHub Actions, nginx |

Versi, lisensi, dan alasan pemakaian semuanya ada di [docs/teknologi.md](docs/teknologi.md).

Model yang dipakai:

| Model | Tugas | Lisensi |
| --- | --- | --- |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Mencari letak wajah dan lima titik wajah | MIT |
| [FairFace](https://github.com/dchen236/FairFace) ([versi ONNX](https://github.com/yakhyo/fairface-onnx)) | Rentang usia dan gender | CC BY 4.0 |
| [FER+](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus) | Delapan ekspresi | MIT |
| [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Mencocokkan wajah | Apache-2.0 |

## API

```bash
curl -F "file=@foto.jpg" http://localhost:8000/api/analyze
curl -F "first=@a.jpg" -F "second=@b.jpg" http://localhost:8000/api/compare
```

Penjelasan tiap alamat, isi jawaban, dan kode galat ada di [docs/api.md](docs/api.md). Dokumentasi yang bisa langsung dicoba ada di `/api/docs`.

## Test

```bash
pip install -r requirements-dev.txt
python -m pytest                     # unit, API, dan antarmuka (perlu Google Chrome)
python -m pytest -m "not browser"    # unit dan API saja, beberapa detik
node --test "tests/js/*.test.js"     # logika antarmuka, perlu Node.js 22
```

Rinciannya ada di [docs/pengujian.md](docs/pengujian.md). Setiap push diperiksa otomatis oleh GitHub Actions, termasuk build image Docker.

## Susunan folder

```
app/            server, API, dan mesin analisis
web/            antarmuka (HTML, CSS, JavaScript, font, foto contoh)
models/         model hasil unduhan, tidak ikut disimpan di git
infra/          berkas untuk menjalankan di VPS
tests/          unit test, test API, test JavaScript, dan test browser
docs/           dokumentasi
```

## Batas dan privasi

- Usia, gender, dan ekspresi adalah **perkiraan dari penampilan** dan bisa meleset. Pencocokan wajah juga bisa salah. Jangan dipakai untuk absensi, membuka kunci, atau membuktikan identitas.
- Aplikasi tidak bisa membedakan orang asli dari fotonya.
- Foto diproses di memori server lalu dibuang. Nama dan data wajah tersimpan hanya ada di browser pengguna.
- Simpan wajah orang lain hanya kalau orangnya setuju.

## Dokumentasi

| Dokumen | Isi |
| --- | --- |
| [Panduan lengkap](docs/PANDUAN.md) | Menjalankan, pengaturan, Docker, deploy, membatalkan rilis, dan mengatasi masalah |
| [Teknologi](docs/teknologi.md) | Semua yang dipakai, beserta versi, lisensi, dan alasannya |
| [Arsitektur](docs/arsitektur.md) | Alur data, tugas tiap berkas, dan alasan di balik keputusan |
| [API](docs/api.md) | Semua alamat, parameter, jawaban, dan galat |
| [Foto contoh](docs/foto-contoh.md) | Asal setiap foto contoh, dan cara menambahnya |
| [Riwayat versi](docs/riwayat-versi.md) | Yang berubah di setiap versi |
| [Keamanan](docs/keamanan.md) | Yang dilindungi, penjagaannya, pemeriksaan otomatis, dan batasnya |
| [Pengujian](docs/pengujian.md) | Apa yang diuji, cara menjalankannya, dan apa yang belum |
| [Konteks proyek](docs/konteks/README.md) | Aturan, pengetahuan dasar, resep kerja, dan rencana fitur untuk yang melanjutkan proyek ini |

Foto contoh berasal dari NASA dan hanya dipakai sebagai ilustrasi. NASA tidak terkait dengan proyek ini. Font [Hanken Grotesk](https://github.com/marcologous/hanken-grotesk) memakai lisensi OFL.

## Hak cipta

© Muhammad Ketsar Ali. Hak cipta dilindungi.
