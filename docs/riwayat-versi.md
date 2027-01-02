# Riwayat versi

Yang berubah bagi pengguna dan pengelola di setiap versi, dari yang terbaru. Rincian tiap perubahan ada di [daftar commit](https://github.com/ketsar28/real-time-facial-recognition-app/commits/main).

## 2.3.2 (2 Januari 2027)

- Pemindai yang mencari berkas rahasia langsung diputus, lalu alamatnya diblokir satu jam.
- Kiriman foto yang disuruh situs lain lewat browser pengunjung ditolak.
- Permintaan halaman per alamat dibatasi, dan berkas cadangan yang terlalu besar ditolak.

## 2.3.1 (1 Januari 2027)

- Tahun hak cipta di kaki halaman berganti sendiri setiap tahun, tanpa mengubah kode atau menyalakan ulang server.
- Panduan memantau situs dan mengisi keterangan repo.

## 2.3.0 (1 Januari 2027)

- Efek yang sebelumnya hanya muncul dengan kursor sekarang punya padanan di layar sentuh.
- Foto pembuka bisa digeser dari wajah ke wajah, dan foto contoh bergerak saat berada di tengah layar.
- Di HP, foto hasil tetap terlihat di atas dan wajah yang sedang dibaca ikut disorot.
- Beberapa foto bisa dipindah dengan geseran jari.

## 2.2.1 (31 Desember 2026)

- Foto beresolusi sangat besar memakai memori lebih sedikit, dan jumlah kiriman yang ditahan bersamaan dibatasi.
- Batas kiriman per alamat di server, header HSTS, dan berkas luar yang dikunci di dokumentasi API.
- Celah keamanan paket diperiksa otomatis setiap minggu. Lihat [keamanan.md](keamanan.md).
- Foto contoh dimuat ulang saat internet baru kembali.

## 2.2.0 (31 Desember 2026)

- Samarkan wajah sebelum foto dibagikan.
- Saring foto menurut orang, dan pilih wajah saat membandingkan foto kelompok.
- Cadangkan dan pulihkan wajah tersimpan.
- Nilai kemiripan ditampilkan di samping nama.
- Ringkasan sesi kamera, dan perbaikan tombol ganti kamera di laptop dengan beberapa webcam.
- Galeri foto contoh laki-laki dan perempuan, pasangan contoh, dan pilihan acak.
- Alamat dan keterangan sendiri untuk tiap halaman, peta situs, dan pemasangan di layar utama HP.
- Gambar tampilan lebih kecil, dan beranda berhenti menggambar saat bingkainya diam.

## 2.1.0 (31 Desember 2026)

- Beranda baru dengan foto layar penuh dan adegan gulir perjalanan satu wajah.
- Animasi saat foto dibaca dan dibandingkan.
- Semua halaman dirapikan untuk layar kecil dan HP yang dimiringkan.
- Nama pemilik di kaki halaman.
- Peringatan saat menyimpan wajah yang kurang jelas.
- Panduan merilis di VPS, dokumen teknologi, dan folder konteks proyek.

## 2.0.0 (28 Desember 2026)

Ditulis ulang seluruhnya, menggantikan versi Streamlit.

- Kamera langsung di browser dengan pelacakan banyak wajah dan grafik ekspresi.
- Analisis banyak foto, perbandingan dua wajah, dan wajah tersimpan yang datanya hanya ada di browser.
- Model baru: YuNet, FairFace, FER+, dan SFace.
- REST API, Docker, serta pemeriksaan otomatis setiap push.
