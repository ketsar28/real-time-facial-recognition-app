# Pengujian

| Kelompok | Letak | Yang diperiksa |
| --- | --- | --- |
| Unit | `tests/test_engine.py`, `test_imageio.py`, `test_models.py`, `test_capacity.py` | Perhitungan, pembacaan foto, unduhan model, antrean, dan hasil model pada foto contoh |
| API | `tests/test_api.py` | Setiap alamat, isi jawaban, batas ukuran, semua kode galat, dan header keamanan |
| Keamanan | `tests/test_security.py` | Batas kiriman serentak, header, berkas di luar folder web, dan sidik berkas luar |
| Halaman | `tests/test_pages.py` | Judul dan keterangan tiap alamat, peta situs, data terstruktur, dan ikon |
| JavaScript | `tests/js/` | Pelacakan wajah, pencocokan nama, label, CSV, cadangan, kelengkapan daftar berkas, dan foto contoh |
| Antarmuka | `tests/browser/` | Alur pengguna di Google Chrome dengan kamera tiruan |

## Menjalankan

```bash
python -m pytest                       # semua test Python
python -m pytest -m "not browser"      # tanpa membuka Chrome
python -m pytest -m browser            # hanya antarmuka
python -m pytest -k bandingkan         # hanya yang namanya cocok
python -m pytest -m "not browser" --cov=app --cov-report=term-missing
node --test "tests/js/*.test.js"
```

Test memakai model sungguhan, bukan tiruan, jadi `python -m app.models` harus sudah pernah dijalankan.

## Yang diuji di antarmuka

- Kamera menyala, wajah dilacak, nama disimpan lalu langsung dikenali, dan kamera benar-benar mati saat pindah halaman
- Izin kamera ditolak
- Beranda bergerak antar wajah, dan adegan gulirnya menjelaskan langkah yang benar
- Dengan pengaturan "kurangi gerakan", tidak ada animasi dan semua isi langsung terbaca
- Di HP tiruan dengan layar sentuh: beranda digeser antar wajah dan tetap bisa digulir, contoh di tengah layar ikut bergerak, sorotan wajah mengikuti kartu yang dibaca (tegak dan miring), dan foto berpindah dengan geseran
- Efek layar sentuh tidak muncul di komputer, atau saat "kurangi gerakan" dipilih
- Foto dipilih, diseret, dan ditempel, lalu diperbesar, diganti, dihapus, dan diunduh
- Foto contoh dipilih dari galeri, ditambahkan saat halaman sudah berisi foto, dan diacak
- Berkas rusak dan foto tanpa wajah
- Wajah yang disamarkan tidak lagi ditemukan saat foto unduhannya dianalisis ulang
- Cadangan dipulihkan setelah data dihapus, dan berkas rusak ditolak
- Foto disaring menurut orang
- Wajah lain dipilih di foto kelompok saat membandingkan
- Ringkasan sesi kamera, dan ganti kamera dengan dua webcam
- Setiap halaman punya alamat, tombol kembali, dan tetap terbuka tanpa internet
- Penggambaran beranda beristirahat saat bingkainya diam
- Cadangan yang terlalu besar ditolak
- Nama pemilik dan tahun berjalan tampil di kaki setiap halaman, dan tahunnya berganti sendiri tanpa menyalakan ulang server
- Dua foto dibandingkan, dengan garis penghubung yang muncul lalu hilang saat fotonya dihapus
- Wajah tersimpan tetap ada setelah halaman dimuat ulang, diganti namanya, dikenali di foto lain, dan dihapus
- Semua halaman muat di enam ukuran layar, termasuk HP yang dimiringkan: tidak melebar ke samping, tombol cukup besar, dan tombol kamera terlihat tanpa menggulir
- Hasil foto, nama yang panjang, hasil perbandingan, dan kamera yang menyala tetap muat di layar terkecil, tegak maupun miring
- Tidak ada galat JavaScript di semua alur di atas

## Pemeriksaan otomatis

`.github/workflows/periksa.yml` berjalan setiap push: gaya kode, semua test di atas, lalu build image Docker dan mencoba container-nya dengan foto contoh dan dengan empat kiriman foto 24 megapiksel yang bersamaan.

`.github/workflows/keamanan.yml` memeriksa celah keamanan paket setiap Senin, dan setiap kali daftar paket berubah. Lihat [keamanan.md](keamanan.md).

## Yang belum diuji

- **Performa di bawah beban.** Belum ada pengukuran untuk banyak pengguna sekaligus.
- **Akurasi pada data besar.** Hasil model hanya dibandingkan dengan belasan foto. Angka akurasi resmi ada di halaman masing-masing model.
- **Kamera di HP sungguhan**, Safari, dan Firefox. Test otomatis hanya memakai Chrome.
