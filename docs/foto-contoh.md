# Foto contoh

Semua foto contoh berasal dari [arsip foto NASA](https://images.nasa.gov). Foto NASA umumnya bebas hak cipta dan boleh dipakai selama tidak memberi kesan bahwa NASA atau orang di dalamnya mendukung sebuah produk ([aturannya](https://www.nasa.gov/nasa-brand-center/images-and-media/)). Karena itu halaman Foto dan Tentang menyebut bahwa fotonya hanya ilustrasi.

Fotonya hanya dipotong dan dikecilkan. Wajahnya tidak diubah.

## Asal foto di `web/img/contoh/`

Cari nomornya di arsip NASA untuk melihat foto aslinya.

| Berkas | Nomor NASA |
| --- | --- |
| `jessica-meir.webp` | NHQ202009150005 |
| `victor-glover.webp` | NHQ202009150002 |
| `mae-jemison.webp` | s87-45893 |
| `koichi-wakata.webp` | jsc2007e19404 |
| `koichi-wakata-1992.webp` | s92-44960 |
| `stephanie-wilson.webp` | jsc2008e005286 |
| `stephanie-wilson-2020.webp` | NHQ202009160005 |
| `leland-melvin.webp` | 201101060002HQ |
| `ellen-ochoa.webp` | jsc2014e037863 |
| `frank-rubio.webp` | NHQ202009160009 |
| `jasmin-moghbeli.webp` | NHQ202009080004 |
| `charles-bolden.webp` | 200907290001HQ |
| `charles-bolden-1986.webp` | S86-37233 |
| `nicole-mann.webp` | NHQ202009150004 |
| `raja-chari.webp` | NHQ202009080001 |
| `kayla-barron.webp` | NHQ202009160003 |
| `luke-delaney.webp` | jsc2024e013684_alt |
| `scott-kelly.webp` | S99-05705 |
| `scott-kelly-2019.webp` | NHQ201907080003 |
| `mark-kelly.webp` | jsc2005e20603 |
| `swafoto-sepuluh.webp` | jsc2025e075922_alt |
| `empat-astronaut.webp` | s131e007943 |
| `swafoto-berdua.webp` | iss073e0658307 |
| `awak-stasiun.webp` | iss065e440627 |

Berkas berakhiran `-kecil` adalah versi kecilnya untuk galeri. Foto `contoh-a`, `contoh-b`, `contoh-c`, dan `contoh-kelompok` ada langsung di `web/img/`. Beranda dan test juga memakainya, jadi jangan diganti tanpa membaca [daftar yang harus diubah bersamaan](konteks/kode.md#yang-harus-diubah-bersamaan).

## Yang perlu diketahui

- **Saudara kembar terbaca sebagai orang yang sama**, dengan nilai sekitar 0,76. Itu memang batas pencocokan wajah, dan contohnya sengaja dipasang supaya pengunjung melihatnya sendiri.
- Mesin salah membaca gender di beberapa foto lain yang sempat dicoba. Foto itu tidak dipasang, jadi hasil di galeri **bukan ukuran akurasi**.

## Menambah foto

1. Pakai foto yang izinnya jelas. Jangan memakai foto orang tanpa izin, dan jangan memakai foto anak-anak.
2. Potong dengan perbandingan 4 : 5, paling besar 720 x 900 piksel, lalu simpan sebagai `nama-orang.webp`. Untuk foto bersama, sisi terpanjangnya 1600 piksel.
3. Buat versi kecil `nama-orang-kecil.webp`: 176 x 220 piksel, atau 360 x 220 untuk foto bersama.
4. Taruh keduanya di `web/img/contoh/`, lalu daftarkan di `web/js/gallery.js`: `PORTRAITS`, `GROUPS`, atau `PAIRS`.
5. Tambahkan baris di tabel atas. Untuk foto bersama, tulis juga jumlah wajahnya di `test_galeri_contoh_terbaca_semua`.
6. Jalankan `python -m pytest -k "contoh or galeri"` dan `node --test "tests/js/*.test.js"`.
