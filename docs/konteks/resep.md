# Resep pekerjaan

Langkah untuk pekerjaan yang berulang. Semua resep berakhir dengan [Selesai](#selesai).

- [Menyiapkan dan menjalankan](#menyiapkan-dan-menjalankan)
- [Menambah halaman](#menambah-halaman)
- [Menambah alamat API](#menambah-alamat-api)
- [Menambah ciri wajah baru](#menambah-ciri-wajah-baru)
- [Mengganti atau menambah model](#mengganti-atau-menambah-model)
- [Mengubah batas pencocokan](#mengubah-batas-pencocokan)
- [Mengubah data tersimpan](#mengubah-data-tersimpan)
- [Menambah tempat unggah](#menambah-tempat-unggah)
- [Mencari penyebab masalah](#mencari-penyebab-masalah)
- [Menguji](#menguji)
- [Memperbarui paket](#memperbarui-paket)
- [Merilis](#merilis)

## Menyiapkan dan menjalankan

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows. Di macOS dan Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m app                     # http://localhost:8000
```

Perubahan di `web/` cukup dimuat ulang di browser. Perubahan kode Python perlu dijalankan ulang, atau pakai `uvicorn app.main:app --reload`.

## Menambah halaman

1. Tambahkan `<section class="view" id="view-NAMA" hidden>` dan tautan menunya di `web/index.html`.
2. Tambahkan judulnya ke `TITLES` di `web/js/main.js`.
3. Buat `web/js/NAMA.js` dengan fungsi `setup()`, lalu panggil dari `main.js`.
4. Kalau halamannya menerima foto, arahkan seretan dan tempelan di `receiveFiles`.
5. Tambahkan halamannya ke `test_semua_halaman_muat_di_layar`.
6. Periksa apakah menu masih muat di lebar 320 piksel.

## Menambah alamat API

1. Tulis bentuk jawabannya di `app/schemas.py`.
2. Tambahkan rutenya di `app/main.py`, di atas `app.mount("/")`. Kalau di bawahnya, alamatnya tidak akan pernah terpanggil.
3. Baca kiriman dengan `read_upload`, buka foto dengan `load_bgr`, dan jalankan lewat antrean.
4. Kalau menerima lebih dari satu foto, sesuaikan `BodyLimit`.
5. Uji jawaban benar, foto rusak, foto terlalu besar, dan server ramai di `tests/test_api.py`.
6. Tulis di [api.md](../api.md), lengkap dengan contoh `curl` dan kode galatnya.

## Menambah ciri wajah baru

1. Tambahkan modelnya dengan resep di bawah.
2. Tambahkan kolom di `Face` dan bacaannya di `read_attributes` pada `app/engine.py`.
3. Tambahkan ke `FaceOut` dan `face_out` di `app/schemas.py`.
4. Ratakan nilainya di `#merge` pada `web/js/tracker.js` supaya tulisan kamera tidak berkedip.
5. Tampilkan di `web/js/cards.js` dan tambahkan kolom CSV di `photos.js`.
6. Ukur lagi waktu analisis dan memori. Batas memori di server 768 MB.
7. Jelaskan batas kemampuannya di halaman Tentang.

## Mengganti atau menambah model

1. Pastikan lisensinya mengizinkan pemakaian ini.
2. Catat di `MODELS` pada `app/models.py`: alamat yang terkunci ke satu commit atau rilis, SHA-256, tugas, dan lisensi.
3. Baca contoh resmi modelnya untuk ukuran, urutan warna, dan rentang nilai masukan. Tulis di [pengetahuan.md](pengetahuan.md#masukan-tiap-model).
4. Bandingkan hasilnya dengan contoh resmi pada foto yang sama sebelum dipakai.
5. Perbarui test jumlah keluaran, tabel model di README, dan halaman Tentang.
6. Kalau yang diganti model pencocokan, baca dulu [akibatnya bagi data tersimpan](pengetahuan.md#kalau-model-pencocokan-diganti).

## Mengubah batas pencocokan

1. Kumpulkan dasar angkanya. Jangan mengubahnya dari satu atau dua foto.
2. Ubah `MATCH_THRESHOLD` atau `MAYBE_THRESHOLD` di `app/engine.py`, dan nilainya di `web/js/format.js`.
3. Perbarui [api.md](../api.md), [arsitektur.md](../arsitektur.md), dan [pengetahuan.md](pengetahuan.md).

## Mengubah data tersimpan

1. Naikkan versi di `indexedDB.open("kenali-wajah", ...)` pada `web/js/people.js`.
2. Ubah data lama di `onupgradeneeded` tanpa menghapusnya.
3. Uji dari versi lama: simpan orang dengan kode lama, muat kode baru, lalu pastikan orangnya masih dikenali.

## Menambah tempat unggah

1. Pilih berkas dengan `pickFiles` dan siapkan dengan `preparePhoto`, yang membetulkan arah dan membuang lokasi foto.
2. Arahkan seretan dan tempelan lewat `receiveFiles` di `main.js`.
3. Sediakan perbesar, ganti, dan hapus. Contohnya di `photos.js` dan `compare.js`.
4. Panggil `URL.revokeObjectURL` saat foto diganti atau dihapus.

## Mencari penyebab masalah

1. Buka `/api/health` dan `/api/info` untuk memastikan server dan versinya.
2. Coba foto contoh di halaman Foto. Hasilnya harus tujuh wajah. Kalau benar, masalahnya ada di foto atau kamera, bukan di server.
3. Kirim foto yang bermasalah langsung ke API dengan `curl` untuk memisahkan masalah server dari antarmuka.
4. Buka Console dan Network di browser untuk pesan galat dan status permintaan.
5. Di server: `sudo docker compose logs --tail 50` di folder `~/kenali-wajah`.
6. Tulis test yang gagal karena masalah itu, baru perbaiki.

Gejala yang umum ada di [PANDUAN bagian 9](../PANDUAN.md#9-kalau-ada-masalah).

## Menguji

```bash
ruff check . && ruff format --check .
python -m pytest -m "not browser"
python -m pytest -m browser            # perlu Google Chrome
node --test "tests/js/*.test.js"       # perlu Node.js 22
```

- Nama test ditulis sebagai kalimat Indonesia yang menyebut perilakunya, misalnya `test_foto_tanpa_wajah_bukan_galat`.
- Test memakai model sungguhan. Yang ditiru hanya jaringan, waktu, dan kamera.
- Test browser gagal bila ada galat JavaScript, walaupun alurnya terlihat berhasil.
- Perubahan tampilan juga dilihat langsung di lebar 320, 390, 768, dan 1280 piksel, terang dan gelap.

## Memperbarui paket

1. Ubah versinya di `requirements.txt` atau `requirements-dev.txt`, satu paket per commit.
2. Baca catatan rilisnya, terutama untuk OpenCV, NumPy, dan ONNX Runtime.
3. Jalankan semua test, lalu coba kamera dan foto contoh.

## Merilis

Langkah lengkap ada di [PANDUAN bagian 7](../PANDUAN.md#7-deploy), dan cara mundur di [bagian 8](../PANDUAN.md#8-membatalkan-rilis). Ringkasnya:

1. Pastikan pemeriksaan otomatis di `main` hijau.
2. Naikkan `VERSION`, catat perubahannya di [riwayat-versi.md](../riwayat-versi.md), commit, push, lalu beri tanda `vX.Y.Z` dengan nomor yang sama.
3. Tunggu pekerjaan **Rilis** selesai.
4. Di server, ubah `WAJAH_TAG`, unduh, lalu nyalakan.
5. Periksa `/api/health`, foto contoh, kamera, dan situs lain di server yang sama.

Nomor versi: angka terakhir untuk perbaikan, angka tengah untuk fitur baru, angka pertama bila API berubah sehingga pemakai lama terganggu.

## Selesai

- [ ] Gaya kode dan semua test lolos.
- [ ] Sudah dilihat di ukuran HP dan laptop, terang dan gelap.
- [ ] Janji privasi di [aturan.md](aturan.md) masih benar.
- [ ] README, dokumen terkait, dan [status.md](status.md) diperbarui.
- [ ] Di-commit per hal dan di-push.
- [ ] Pemilik diberi tahu apa yang belum diuji.
