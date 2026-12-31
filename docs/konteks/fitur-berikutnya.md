# Kekurangan dan fitur berikutnya

Disusun 31 Desember 2026 dari pembacaan seluruh kode versi 2.0.0. Belum ada yang dikerjakan. Urutannya adalah usulan, dan pemilik yang memutuskan.

Ukuran pekerjaan: **S** satu atau dua berkas, **M** beberapa berkas, **L** menyentuh server, antarmuka, dan data sekaligus.

## Ringkasan

| No | Pekerjaan | Jenis | Ukuran |
| --- | --- | --- | --- |
| [A1](#a1-domain-dan-https) | Domain dan https | Menunggu pemilik | S |
| [A2](#a2-ganti-kamera-di-laptop) | Ganti kamera di laptop tidak berpindah | Perbaikan | S |
| [A3](#a3-wajah-tersimpan-bisa-dihapus-browser) | Wajah tersimpan bisa dihapus browser | Perbaikan | S |
| [A4](#a4-penanda-model-di-data-tersimpan) | Penanda model di data tersimpan | Perbaikan | S |
| [A5](#a5-peringatan-saat-menyimpan-wajah-yang-kurang-jelas) | Peringatan saat menyimpan wajah yang kurang jelas | Perbaikan | S |
| [A6](#a6-gambar-pratinjau-tautan) | Gambar pratinjau tautan | Perbaikan | S |
| [A7](#a7-lisensi-dan-keterangan-repo) | Lisensi dan keterangan repo | Menunggu pemilik | S |
| [B1](#b1-cadangkan-dan-pulihkan-wajah-tersimpan) | Cadangkan dan pulihkan wajah tersimpan | Fitur | M |
| [B2](#b2-samarkan-wajah) | Samarkan wajah | Fitur | M |
| [B3](#b3-tampilkan-seberapa-mirip) | Tampilkan seberapa mirip | Fitur | S |
| [B4](#b4-pilih-wajah-saat-membandingkan) | Pilih wajah saat membandingkan | Fitur | M |
| [B5](#b5-cari-satu-orang-di-banyak-foto) | Cari satu orang di banyak foto | Fitur | M |
| [B6](#b6-kelompokkan-wajah-yang-sama) | Kelompokkan wajah yang sama | Fitur | M |
| [B7](#b7-ringkasan-sesi-kamera) | Ringkasan sesi kamera | Fitur | M |
| [B8](#b8-foto-heic-dari-iphone) | Foto HEIC dari iPhone | Fitur | M |
| [B9](#b9-pasang-sebagai-aplikasi-di-hp) | Pasang sebagai aplikasi di HP | Fitur | M |
| [B10](#b10-bahasa-inggris) | Bahasa Inggris | Fitur | L |
| [B11](#b11-membaca-video) | Membaca video | Fitur | L |
| [C1](#c1-tes-performa) | Tes performa | Menunggu pemilik | M |
| [C2](#c2-ukur-akurasi-pencocokan) | Ukur akurasi pencocokan | Mutu | M |
| [C3](#c3-uji-di-safari-firefox-dan-hp) | Uji di Safari, Firefox, dan HP | Mutu | M |
| [C4](#c4-pemantauan) | Pemantauan | Operasional | M |
| [C5](#c5-pemeriksaan-paket-otomatis) | Pemeriksaan paket otomatis | Operasional | S |
| [C6](#c6-kunci-api) | Kunci API | Operasional | L |

**Usulan urutan:** A1 sampai A6, lalu B1 dan B2, kemudian C3. Sisanya mengikuti kebutuhan.

---

## A. Dibereskan lebih dulu

### A1. Domain dan https

Kamera hanya menyala di alamat https. Aplikasinya sudah berjalan di server, tetapi domainnya belum diarahkan.

- **Pemilik:** menambah catatan DNS jenis `A` ke alamat server.
- **Lalu:** pasang https dengan `certbot`, seperti di [PANDUAN bagian 7](../PANDUAN.md#7-deploy).
- **Selesai bila:** `/api/health` menjawab lewat https, kamera menyala dari HP dan laptop, dan situs lain di server tetap normal.

### A2. Ganti kamera di laptop

Tombol **Ganti kamera** menukar kamera depan dan belakang. Webcam laptop tidak punya keterangan itu, jadi dengan dua webcam yang terbuka tetap kamera yang sama. Sudah dicoba di Chrome dengan dua kamera tiruan.

- **Kerjakan di:** `start()` dan tombol `#cam-flip` di `web/js/camera.js`. Pilih kamera berikutnya dengan `deviceId` dari `enumerateDevices()`, dan tetap pakai `facingMode` untuk pembukaan pertama.
- **Selesai bila:** dengan dua kamera tiruan, menekan tombol berpindah kamera, menekan lagi kembali ke kamera pertama, dan ada testnya. Pencerminan gambar tetap benar di HP.

### A3. Wajah tersimpan bisa dihapus browser

Aplikasi belum meminta penyimpanan tetap, jadi browser boleh menghapus data saat ruangnya habis. Safari juga menghapus data situs yang lama tidak dibuka.

- **Kerjakan di:** `web/js/people.js`. Panggil `navigator.storage.persist()` setelah orang pertama disimpan.
- **Selesai bila:** permintaannya hanya sekali, penolakan tidak mengganggu penyimpanan, dan halaman Tersimpan menjelaskan bahwa data bisa hilang bila data situs dibersihkan. Perlindungan sepenuhnya ada di B1.

### A4. Penanda model di data tersimpan

Sidik wajah tidak mencatat model asalnya. Kalau SFace diganti, semua wajah tersimpan salah cocok tanpa peringatan. Lebih mudah dibereskan sekarang, sebelum ada banyak pengguna.

- **Kerjakan di:** `web/js/people.js`. Simpan `model` di setiap contoh, dan anggap data lama berasal dari SFace 2021dec. `recognize` di `format.js` melewati contoh dari model lain.
- **Selesai bila:** data dari versi lama tetap dikenali, dan contoh dari model lain diabaikan tanpa dihapus.

### A5. Peringatan saat menyimpan wajah yang kurang jelas

Halaman Tersimpan memberi catatan bila wajahnya kecil atau menoleh. Menyimpan dari Kamera dan Foto tidak memberi catatan itu, padahal contoh yang buruk membuat orangnya sulit dikenali.

- **Kerjakan di:** `save()` di `camera.js` dan `photos.js`, dengan `noteText(face.notes)` sebagai `hint`.
- **Selesai bila:** ketiga jalan menyimpan memberi peringatan yang sama, dan pengguna tetap boleh melanjutkan.

### A6. Gambar pratinjau tautan

`og:image` memakai alamat pendek `/img/bagikan.jpg`. Banyak aplikasi pesan membutuhkan alamat lengkap, jadi gambarnya bisa tidak muncul saat tautan dibagikan.

- **Bergantung pada:** A1, karena butuh nama domain.
- **Kerjakan di:** `web/index.html`. Tulis alamat lengkap, lalu tambahkan `og:url`, `canonical`, dan `robots.txt`.
- **Selesai bila:** pratinjau muncul saat tautan dikirim di WhatsApp.

### A7. Lisensi dan keterangan repo

Repo belum punya berkas `LICENSE`, sehingga orang lain secara hukum tidak bisa memakai kodenya. Kolom keterangan dan alamat situs di GitHub juga kosong.

- **Pemilik:** memilih lisensi, misalnya MIT. Atribusi FairFace (CC BY 4.0) harus tetap ada di README.

---

## B. Fitur

### B1. Cadangkan dan pulihkan wajah tersimpan

Data hanya ada di satu browser, jadi ganti HP berarti mulai dari awal.

- **Cara kerja:** tombol "Unduh cadangan" dan "Pulihkan" di halaman Tersimpan, berupa satu berkas JSON. Semuanya di browser, tanpa server.
- **Kerjakan di:** `saved.js` dan `people.js`. Sertakan nomor versi format dan penanda model dari A4.
- **Selesai bila:** cadangan bisa dipulihkan di browser lain, orang bernama sama digabung dan bukan digandakan, berkas rusak ditolak tanpa mengubah data, dan pengguna diingatkan bahwa berkasnya berisi data wajah.

### B2. Samarkan wajah

Mengaburkan wajah sebelum foto dibagikan, misalnya wajah orang yang tidak setuju difoto.

- **Cara kerja:** di halaman Foto, pilih "Semua wajah", "Selain yang tersimpan", atau wajah tertentu, lalu unduh.
- **Kerjakan di:** `draw.js` dan `photos.js`. Cukup letak wajah yang sudah ada, tanpa model baru.
- **Perhatikan:** pakai kotak-kotak besar atau warna penuh. Kabur tipis kadang masih bisa dikenali. Berkas unduhannya harus gambar yang sudah digabung.
- **Selesai bila:** hasil unduhan tidak lagi terbaca sebagai wajah yang sama oleh aplikasi ini, dan foto asli di layar tidak berubah.

### B3. Tampilkan seberapa mirip

Saat orang dikenali, pengguna tidak tahu seberapa yakin hasilnya. Wajah di zona ragu juga tidak diberi keterangan apa pun.

- **Kerjakan di:** `recognize` di `format.js`, `cards.js`, dan `tracker.js`. Untuk nilai 0,363 sampai 0,46, tampilkan "Mungkin NAMA" tanpa mengisi nama.
- **Selesai bila:** nama pasti dan nama yang masih ragu terlihat berbeda, tulisannya tidak berkedip di kamera, dan CSV punya kolom kemiripan.

### B4. Pilih wajah saat membandingkan

Sekarang yang dipakai selalu wajah terbesar, jadi foto kelompok sulit dibandingkan.

- **Cara kerja:** kalau ada beberapa wajah, pengguna mengetuk wajah yang dimaksud.
- **Kerjakan di:** `compare.js`. Ambil sidik wajah lewat `/api/analyze?mode=detect&embedding=true`, lalu hitung di browser dengan `similarity`. API lama tidak perlu berubah.
- **Selesai bila:** wajah terbesar tetap menjadi pilihan awal, dan mengganti pilihan langsung memperbarui hasil.

### B5. Cari satu orang di banyak foto

- **Cara kerja:** pilih satu orang tersimpan, lalu hanya foto yang memuatnya yang tampil. Berguna untuk memilah foto acara.
- **Kerjakan di:** `photos.js`. Sidik wajah tiap foto sudah ada di memori.
- **Perhatikan:** batas 20 foto dan pembacaan satu per satu mungkin perlu dinaikkan. Ukur dulu pemakaian memori browser.
- **Selesai bila:** hasil penyaringan benar pada foto contoh, dan ada pesan yang jelas bila tidak ditemukan.

### B6. Kelompokkan wajah yang sama

- **Cara kerja:** wajah dari semua foto dikelompokkan, lalu pengguna memberi nama per kelompok sekali saja.
- **Kerjakan di:** berkas baru di `web/js/` supaya bisa diuji tanpa browser, lalu dipakai `photos.js`.
- **Perhatikan:** batas 0,46 dibuat untuk membandingkan dua foto. Pengelompokan mudah menyambungkan orang berbeda secara berantai, jadi bandingkan dengan seluruh anggota kelompok.
- **Selesai bila:** wajah di zona ragu tidak ikut digabung, dan pengguna bisa mengeluarkan wajah yang salah.

### B7. Ringkasan sesi kamera

Grafik ekspresi hanya mencatat 60 detik dan hilang saat kamera dimatikan.

- **Cara kerja:** setelah kamera dimatikan, tampilkan lama sesi, jumlah wajah terbanyak, dan pembagian ekspresi, dengan tombol unduh CSV.
- **Kerjakan di:** `EmotionLog` di `tracker.js` dan `camera.js`.
- **Perhatikan:** jangan mencatat nama kecuali diminta pengguna. Jangan menyebut hasilnya sebagai ukuran suasana hati atau kinerja.

### B8. Foto HEIC dari iPhone

Foto dibuka oleh browser, jadi berkas HEIC yang dipindahkan ke laptop kemungkinan ditolak di browser yang tidak mendukungnya. Belum dicoba dengan berkas asli.

- **Pilihan:** kirim berkas aslinya ke server dan buka dengan `pillow-heif`, atau tampilkan petunjuk cara mengubahnya ke JPG.
- **Perhatikan:** jalur server berarti lokasi GPS ikut terkirim. Halaman Tentang menjanjikan lokasi dihapus sebelum dikirim, jadi janji itu harus tetap benar atau tulisannya diubah.

### B9. Pasang sebagai aplikasi di HP

- **Kerjakan di:** `manifest.webmanifest`, ikon PNG, dan service worker untuk tampilan.
- **Bergantung pada:** A1.
- **Perhatikan:** analisis tetap butuh internet, jadi tampilkan pesan yang jelas saat luring. Jangan menyimpan jawaban `/api/`. Pastikan versi baru langsung terpakai setelah rilis.

### B10. Bahasa Inggris

- **Kerjakan di:** satu berkas teks untuk tiap bahasa, pilihan bahasa di bilah atas, dan atribut `lang` yang ikut berubah.
- **Perhatikan:** pesan galat dari server memakai bahasa Indonesia. Terjemahkan di antarmuka berdasarkan `code`, jangan mengubah isi `message`.
- **Selesai bila:** tidak ada teks yang tertinggal, dan ada test yang memastikan kedua bahasa punya kunci yang sama.

### B11. Membaca video

- **Cara kerja:** browser mengambil beberapa gambar per detik dari berkas video, lalu memakai jalur yang sama dengan kamera. Videonya tidak dikirim utuh.
- **Perhatikan:** beban server jauh lebih besar daripada foto. Kerjakan setelah C1.

---

## C. Mutu dan operasional

### C1. Tes performa

Ditunda oleh pemilik. Jangan dimulai sebelum diminta.

- **Yang perlu dijawab:** berapa kamera bisa dipakai bersamaan sebelum pembacaan melambat, dan bagaimana sikap server saat penuh.
- **Perhatikan:** ukur di komputer atau container dengan batas yang sama seperti server. Jangan membebani server asli, karena dipakai bersama.

### C2. Ukur akurasi pencocokan

Batas 0,46 berasal dari belasan foto.

- **Kerjakan:** skrip terpisah yang menghitung salah cocok dan gagal cocok pada kumpulan foto berlisensi jelas, termasuk wajah Asia Tenggara.
- **Selesai bila:** ada tabel hasil untuk beberapa nilai batas, dan sumber datanya tercatat. Foto pengujian tidak ikut masuk repo.

### C3. Uji di Safari, Firefox, dan HP

Test otomatis hanya memakai Chrome.

- **Kerjakan:** jalankan `tests/browser/` dengan Firefox dan WebKit dari Playwright. Kamera tiruan hanya didukung penuh di Chrome, jadi alur kamera diuji di perangkat asli.
- **Selesai bila:** foto, bandingkan, dan wajah tersimpan lolos di ketiganya, dan kamera sudah dicoba di Android dan iPhone.

### C4. Pemantauan

Belum ada yang memberi tahu bila aplikasi mati atau sering menjawab "server ramai".

- **Kerjakan:** pemantau alamat `/api/health` dari luar server, dan hitungan jumlah permintaan, galat, serta waktu proses.
- **Perhatikan:** jangan mencatat isi foto, nama, atau sidik wajah.

### C5. Pemeriksaan paket otomatis

- **Kerjakan:** `.github/dependabot.yml` untuk pip, Docker, dan GitHub Actions, serta `pip-audit` di `periksa.yml`.
- **Sekalian:** `rilis.yml` masih mencoba image dengan 1 CPU, sedangkan server memakai 1,5. Samakan.

### C6. Kunci API

API terbuka untuk siapa saja. Pembatas yang ada hanya antrean di aplikasi dan batas per alamat IP di nginx.

- **Kerjakan hanya bila** API ditawarkan ke pihak lain. Butuh tempat menyimpan kunci, jadi mengubah prinsip "tanpa database".

---

## Sengaja tidak dibuat

| Permintaan | Alasan |
| --- | --- |
| Absensi atau buka kunci dengan wajah | Foto di layar HP sudah cukup untuk menipu aplikasi. Perlu pemeriksaan wajah asli, akurasi yang terukur, dan penyimpanan di server |
| Perkiraan ras | Tidak ada manfaat bagi pengguna, dan rawan disalahgunakan |
| Mencari orang dari internet atau media sosial | Melanggar privasi orang yang fotonya diambil |
| Menilai kejujuran, kepribadian, atau kinerja dari wajah | Tidak punya dasar yang bisa dipertanggungjawabkan |
| Akun dan sinkronisasi wajah ke server | Mengubah janji privasi. B1 menjawab kebutuhan pindah perangkat |
