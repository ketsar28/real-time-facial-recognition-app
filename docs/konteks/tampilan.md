# Tampilan dan bahasa

Semua gaya ada di `web/css/app.css`. Pakai variabel dan kelas yang sudah ada sebelum membuat yang baru.

## Gagasan utama

Kamera atau foto adalah isi utama, dan sisanya mendukung. Gambar di kiri, hasil di kanan, lalu bertumpuk di layar kecil. Tanda khasnya adalah sudut bingkai kuning di sekitar wajah, yang juga dipakai di area unggah.

## Warna

| Variabel | Terang | Gelap | Dipakai untuk |
| --- | --- | --- | --- |
| `--bg` | `#eeeeea` | `#141617` | Latar halaman |
| `--panel` | `#fbfbf8` | `#1d2021` | Kartu dan tombol |
| `--line` | `#d4d5cf` | `#363b3d` | Garis |
| `--ink` | `#17191a` | `#eeefea` | Teks |
| `--muted` | `#595f61` | `#a5acad` | Teks pendukung |
| `--accent` | `#f7bd2c` | sama | Tindakan utama dan bingkai wajah |
| `--danger` | `#a92f29` | `#ef8a83` | Menghapus dan galat |

- Kuning hanya untuk tindakan utama dan bingkai. Satu layar cukup punya satu tombol kuning.
- Tema dipasang lewat `data-theme="gelap"` atau `"terang"` di elemen `html`.
- Setiap ekspresi punya satu warna tetap di `EMOTIONS` pada `format.js`. Warna selalu didampingi tulisan, tidak pernah berdiri sendiri.

## Komponen

| Kelas | Kegunaan |
| --- | --- |
| `btn`, `btn-main`, `btn-big`, `btn-small`, `btn-quiet`, `btn-danger` | Tombol |
| `workbench`, `stage-wrap`, `stage`, `stage-bar`, `panel` | Susunan gambar di kiri dan hasil di kanan |
| `drop`, `drop-hero` | Area unggah |
| `face`, `mood-bar`, `mood-table` | Kartu hasil satu wajah, dibuat oleh `faceCard` |
| `dialog`, `toast`, `veil` | Lapisan di atas halaman |
| `row`, `stack` | Menyusun ke samping atau ke bawah |
| `hint`, `problem`, `notice`, `empty` | Keterangan, galat, dan keadaan kosong |

Font Hanken Grotesk disimpan di `web/fonts/`. Font dari situs lain ditolak oleh pengaturan keamanan.

## Yang harus dijaga

- Tidak ada geser ke samping dari lebar 320 piksel ke atas.
- Area sentuh minimal 40 piksel.
- Semua bisa dipakai dengan keyboard, dan fokusnya terlihat.
- Gerakan berhenti bila pengguna memilih `prefers-reduced-motion`.
- Setiap halaman punya keadaan kosong, sedang memuat, gagal, dan berhasil.
- Ikon hanya untuk logo. Jangan menambah emoji.

## Gaya bahasa

- Sapaan "Anda". Kalimat pendek dan langsung.
- Tombol memakai kata kerja: "Ambil foto", "Hapus", "Ganti nama".
- Pesan galat menyebut masalahnya, lalu langkah berikutnya. Contoh: "Wajahnya keluar dari kamera. Coba lagi."
- Hasil ditulis sebagai kemungkinan: "Kemungkinan besar orang yang sama", bukan "Orang yang sama".
- Angka desimal di layar memakai koma.
- Istilah tetap: wajah tersimpan, contoh wajah, ekspresi, usia, gender. Hindari `embedding`, `deteksi`, dan `model` di luar halaman Tentang.
