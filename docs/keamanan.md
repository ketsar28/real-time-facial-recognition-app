# Keamanan

Pemeriksaan menyeluruh terakhir 31 Desember 2026: kode, paket, riwayat git, container, nginx, dan situs yang sedang berjalan. Pada 2 Januari 2027 situsnya dicoba lagi dengan kiriman aneh, dan pemblokiran pemindai ditambahkan.

## Yang dilindungi

Aplikasi ini tidak punya login, database, atau kunci rahasia, jadi tidak ada akun yang bisa dibobol dan tidak ada data pengguna yang bisa bocor dari server. Yang perlu dijaga ada tiga:

| Yang dijaga | Letaknya | Ancaman utama |
| --- | --- | --- |
| Wajah dan nama tersimpan | Browser pengguna | Skrip asing yang berjalan di halaman |
| Foto yang sedang dibaca | Memori server, sebentar | Tersimpan atau tercatat tanpa sengaja |
| Server | VPS yang dipakai bersama | Kiriman yang menghabiskan memori atau CPU |

## Penjagaannya

### Foto yang dikirim

- Jenis foto dikenali dari isinya, bukan dari nama berkas. Yang diterima hanya JPG, PNG, WebP, dan BMP.
- Ukuran berkas paling besar 10 MB. Resolusinya paling besar 25 megapiksel (WebP 12 megapiksel), dengan sisi terpanjang 16.000 piksel. Batas resolusi diperlukan karena foto 150 KB pun bisa membutuhkan ratusan MB memori saat dibuka.
- Foto di atas 4 megapiksel dibuka satu per satu.
- Jumlah kiriman yang ditahan bersamaan dibatasi, dan analisis memakai antrean. Kelebihannya dijawab "server sedang ramai".
- Foto tidak disimpan. Kiriman yang besar bisa singgah di berkas sementara selama permintaan berjalan, lalu langsung dihapus.

### Halaman

- `Content-Security-Policy` hanya mengizinkan skrip dari situs sendiri, dan melarang skrip di dalam HTML.
- `/api/docs` mengambil tampilannya dari jsDelivr. Versinya dikunci dan isinya dicocokkan dengan sidik berkas, karena halaman itu satu alamat dengan tempat wajah tersimpan. Berkas yang berubah ditolak browser.
- Nama yang diketik pengguna dipasang sebagai teks, tidak pernah sebagai HTML.
- Isi CSV diamankan dari rumus Excel, dan berkas cadangan diperiksa seluruhnya sebelum dipakai.
- Halaman tidak bisa ditampilkan di dalam situs lain, dan browser selalu memakai https (HSTS).
- Situs lain tidak diberi izin membaca jawaban API lewat browser pengunjungnya, dan tidak bisa menyuruh browser itu mengirim foto ke sini.

### Server

- Aplikasi berjalan tanpa akses root, tanpa hak istimewa, dan tanpa izin menulis ke disk. CPU, memori, dan jumlah prosesnya dibatasi.
- Port aplikasi hanya bisa dijangkau nginx di server yang sama.
- Satu alamat IP dibatasi 25 permintaan API per detik dengan 10 yang bersamaan, dan 30 permintaan halaman per detik.
- Yang mencari berkas rahasia atau celah WordPress, seperti `/.env`, `/.git`, dan `/wp-login.php`, langsung diputus tanpa jawaban. Setelah lima kali dalam 10 menit, alamat IP-nya diblokir satu jam oleh fail2ban dari semua situs di server.
- Model dicocokkan dengan SHA-256 saat diunduh, dan versi paket utama dikunci.
- Galat tak terduga hanya dicatat di server. Pengguna menerima pesan umum.

## Kalau ada yang mencoba membobol

| Yang dicoba | Yang terjadi |
| --- | --- |
| Membuka `/.env`, `/.git/config`, atau `/wp-login.php` | Sambungan diputus, lalu alamatnya diblokir |
| Keluar dari folder dengan `/../` atau `%2e%2e` | Ditolak nginx |
| Menulis skrip di alamat halaman | Tidak pernah ditulis ke halaman, dan browser menolak menjalankannya |
| Mengirim skrip atau program yang menyamar sebagai foto | Ditolak, karena isinya diperiksa |
| Memberi nama berkas yang aneh | Diabaikan server, dan ditampilkan sebagai teks biasa |
| Mengirim foto yang sangat besar atau bertubi-tubi | Ditolak atau diminta menunggu |
| Memulihkan cadangan palsu | Ditolak seluruhnya, data lama tidak berubah |
| Mengubah halaman lewat alat pengembang di browser | Hanya mengubah tampilan di perangkatnya sendiri |

## Pemeriksaan otomatis

| Kapan | Yang diperiksa |
| --- | --- |
| Setiap push | `tests/test_security.py`, aturan keamanan Ruff, dan empat kiriman foto 24 megapiksel bersamaan ke container dengan memori 768 MB |
| Setiap Senin, dan saat daftar paket berubah | Celah keamanan yang sudah diketahui di semua paket, dengan pip-audit |

Kalau pemeriksaan hari Senin gagal, GitHub mengirim email. Naikkan versi paket yang disebut, jalankan semua test, lalu rilis.

### Celah yang dikecualikan

| Kode | Paket | Alasan |
| --- | --- | --- |
| GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940) | Pillow 13.0.0 | Celahnya di `ImageMath` dengan foto TIFF. Aplikasi tidak memakai `ImageMath` dan menolak TIFF. Belum ada versi perbaikan saat diperiksa. Hapus pengecualiannya di `.github/workflows/keamanan.yml` setelah Pillow dinaikkan |

## Batas yang perlu diketahui

- **Serangan dari banyak alamat sekaligus** masih bisa membuat aplikasi ini lambat. Batas CPU dan memori menahan supaya aplikasi lain di server tidak ikut terseret.
- **Wajah tersimpan tidak dikunci sandi.** Siapa pun yang bisa membuka browser itu bisa melihatnya. Di komputer bersama, hapus datanya setelah selesai.
- **Berkas cadangan tidak dienkripsi.** Simpan di tempat yang aman.
- **Aplikasi bisa tertipu foto**, jadi jangan dipakai untuk membuka kunci atau membuktikan identitas.

## Mengubah versi tampilan dokumentasi API

Ganti nomor versi di `SWAGGER` pada `app/main.py`, lalu hitung ulang kedua sidik berkasnya:

```bash
curl -s https://cdn.jsdelivr.net/npm/swagger-ui-dist@VERSI/swagger-ui-bundle.js | openssl dgst -sha384 -binary | base64
curl -s https://cdn.jsdelivr.net/npm/swagger-ui-dist@VERSI/swagger-ui.css | openssl dgst -sha384 -binary | base64
```

## Melaporkan celah

Hubungi pemilik lewat [GitHub](https://github.com/ketsar28). Jangan menulis detail celah di Issues yang bisa dibaca umum.
