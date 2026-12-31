# Kekurangan dan fitur berikutnya

Diperbarui 1 Januari 2027, setelah versi 2.3.1. Yang sudah selesai dicatat di [status.md](status.md). Urutannya adalah usulan, dan pemilik yang memutuskan.

Ukuran pekerjaan: **S** satu atau dua berkas, **M** beberapa berkas, **L** menyentuh server, antarmuka, dan data sekaligus.

## Ringkasan

| No | Pekerjaan | Jenis | Ukuran |
| --- | --- | --- | --- |
| [A7](#a7-lisensi-dan-keterangan-repo) | Lisensi dan keterangan repo | Menunggu pemilik | S |
| [B6](#b6-kelompokkan-wajah-yang-sama) | Kelompokkan wajah yang sama | Fitur | M |
| [B8](#b8-foto-heic-dari-iphone) | Foto HEIC dari iPhone | Fitur | M |
| [B10](#b10-bahasa-inggris) | Bahasa Inggris | Fitur | L |
| [B11](#b11-membaca-video) | Membaca video | Fitur | L |
| [C1](#c1-tes-performa) | Tes performa | Menunggu pemilik | M |
| [C2](#c2-ukur-akurasi-pencocokan) | Ukur akurasi pencocokan | Mutu | M |
| [C3](#c3-uji-di-safari-firefox-dan-hp) | Uji di Safari, Firefox, dan HP | Mutu | M |
| [C4](#c4-pemantauan) | Pemantauan | Operasional | M |
| [C5](#c5-pemeriksaan-paket-otomatis) | Pemeriksaan paket otomatis | Operasional | S |
| [C6](#c6-kunci-api) | Kunci API | Operasional | L |

**Usulan urutan:** C3, B8, lalu B6. Sisanya mengikuti kebutuhan.

---

## A. Dibereskan lebih dulu

### A7. Lisensi dan keterangan repo

Repo belum punya berkas `LICENSE`, sehingga orang lain secara hukum tidak bisa memakai kodenya. Kolom keterangan dan alamat situs di GitHub juga kosong.

- **Pemilik:** di halaman repo, tekan ikon roda gigi di samping **About**, lalu isi keterangan dan alamat situs.
- **Pemilik:** memilih lisensi, misalnya MIT kalau kodenya boleh dipakai orang lain. Kalau tidak, biarkan tanpa lisensi. Atribusi FairFace (CC BY 4.0) harus tetap ada di README.

---

## B. Fitur

### B6. Kelompokkan wajah yang sama

- **Cara kerja:** wajah dari semua foto dikelompokkan, lalu pengguna memberi nama per kelompok sekali saja.
- **Kerjakan di:** berkas baru di `web/js/` supaya bisa diuji tanpa browser, lalu dipakai `photos.js`.
- **Perhatikan:** batas 0,46 dibuat untuk membandingkan dua foto. Pengelompokan mudah menyambungkan orang berbeda secara berantai, jadi bandingkan dengan seluruh anggota kelompok.
- **Selesai bila:** wajah di zona ragu tidak ikut digabung, dan pengguna bisa mengeluarkan wajah yang salah.

### B8. Foto HEIC dari iPhone

Foto dibuka oleh browser, jadi berkas HEIC yang dipindahkan ke laptop kemungkinan ditolak di browser yang tidak mendukungnya. Belum dicoba dengan berkas asli.

- **Pilihan:** kirim berkas aslinya ke server dan buka dengan `pillow-heif`, atau tampilkan petunjuk cara mengubahnya ke JPG.
- **Perhatikan:** jalur server berarti lokasi GPS ikut terkirim. Halaman Tentang menjanjikan lokasi dihapus sebelum dikirim, jadi janji itu harus tetap benar atau tulisannya diubah.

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

- **Pemilik:** memasang pemantau `/api/health` dari luar server, lihat [PANDUAN bagian 7](../PANDUAN.md#memantau-situs).
- **Kerjakan:** hitungan jumlah permintaan, galat, serta waktu proses.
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
| Akun dan sinkronisasi wajah ke server | Mengubah janji privasi. Cadangan di halaman Tersimpan menjawab kebutuhan pindah perangkat |
