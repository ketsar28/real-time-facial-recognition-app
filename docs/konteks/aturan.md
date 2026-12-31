# Aturan kerja

## Yang tidak boleh dilanggar

1. **Foto tidak disimpan di server.** Tidak di disk, tidak di catatan server, dan tidak di layanan lain. Halaman Tentang menjanjikan ini kepada pengguna.
2. **Nama dan data wajah hanya ada di browser.** Fitur yang memindahkannya ke server perlu persetujuan pemilik lebih dulu, karena data wajah termasuk data pribadi yang sensitif.
3. **Keluaran ras dari FairFace tidak dibaca, tidak dikirim, dan tidak ditampilkan.** Ada test yang menjaganya.
4. **Bukan alat pembuktian identitas.** Aplikasi tidak bisa membedakan orang asli dari fotonya. Jangan membuat fitur absensi, buka kunci, atau pengawasan di atas mesin yang sekarang.
5. **Hasil selalu disebut perkiraan.** Jangan menulis klaim akurasi yang belum diukur di proyek ini.
6. **Aplikasi lain di server tidak boleh terganggu.** Server dipakai bersama. Jangan membuat image di server, jangan melonggarkan batas CPU dan memori tanpa mengukur, dan jangan mengubah pengaturan milik aplikasi lain.
7. **Jangan menghapus apa pun di server** tanpa persetujuan pemilik untuk tiap barangnya.

## Tulisan dan tampilan

- Bahasa Indonesia yang wajar, singkat, dan mudah dipahami. Istilah teknis hanya di dokumentasi.
- Ikon dipakai sesedikit mungkin. Tombol memakai kata.
- Setiap tempat unggah bisa diklik, diseret ke mana saja di halaman, dan ditempel dengan Ctrl + V. Foto yang sudah masuk bisa diperbesar, diganti, dan dihapus.
- Semua halaman rapi dari lebar 320 piksel sampai layar besar, termasuk HP yang dimiringkan, terang maupun gelap. Rinciannya di [tampilan.md](tampilan.md).

## Git

- Satu commit untuk satu hal, dengan pesan berbahasa Indonesia yang menjelaskan perubahannya, misalnya "Tambah cadangan wajah tersimpan".
- Penulis commit adalah pemilik repo. Jangan menambahkan baris penulis bersama atau tanda "dibuat dengan".
- Nama asisten coding dan penyedianya tidak boleh muncul di kode, komentar, nama berkas, nama folder, dokumen, maupun commit. Jangan membuat berkas instruksi khusus satu alat. Semua konteks cukup di folder ini.
- **Dokumen selalu diperbarui bersama perubahannya**, dalam pekerjaan yang sama. Pekerjaan belum selesai bila dokumennya belum sesuai. Teknologi yang ditambah, diganti, atau dihapus dicatat di [teknologi.md](../teknologi.md).
- Push ke `main` hanya menjalankan pemeriksaan otomatis. Aplikasi baru berganti versi setelah ada tanda `vX.Y.Z` dan server mengunduhnya.

## Cara bekerja dengan pemilik

- Jawab dalam bahasa Indonesia yang santai dan jelas.
- Selesaikan sampai tuntas: kode, test, dokumen, commit, dan push.
- Laporkan apa adanya: yang sudah diuji, yang belum, dan yang menunggu pemilik.
- Tanyakan dulu sebelum menghapus, membayar, atau menulis ulang riwayat git.
- Hentikan hanya proses yang dinyalakan sendiri.
- **Tes performa menunggu perintah pemilik.** Boleh ditawarkan, jangan dimulai sendiri.

## Paket dan model

- Tambah paket hanya bila benar-benar perlu, dan kunci versinya di `requirements.txt`.
- Paket dan model harus berlisensi terbuka. Tulis versi dan lisensinya di [teknologi.md](../teknologi.md).
- Model diunduh dari alamat yang terkunci ke satu commit atau rilis, dan checksum-nya dicatat di `app/models.py`.
