# Status proyek

Diperbarui 2 Januari 2027.

## Keadaan sekarang

| Hal | Keadaan |
| --- | --- |
| Versi | 2.3.2 |
| Cabang | Hanya `main` |
| Alamat | <https://visage.ketsarali.my.id>, berjalan di VPS |
| Test | 167 test Python dan 33 test JavaScript, dijalankan GitHub setiap push |

## Yang sudah jadi

- Kamera langsung dengan pelacakan banyak wajah, usia, gender, ekspresi, nama, dan grafik 60 detik.
- Foto sampai 20 sekaligus, dengan unduhan gambar dan CSV.
- Menyamarkan wajah sebelum foto dibagikan, dan menyaring foto menurut orang.
- Membandingkan dua foto, dengan pilihan wajah untuk foto kelompok.
- Foto contoh yang beragam: 16 wajah, 5 foto bersama, dan 9 pasangan untuk dibandingkan, dengan pilihan acak.
- Nama yang belum pasti ditulis sebagai dugaan, beserta nilai kemiripannya.
- Ringkasan sesi kamera dengan unduhan CSV.
- Wajah tersimpan di browser, sampai lima contoh per orang, dengan cadangan dan pemulihan.
- REST API dengan dokumentasi yang bisa dicoba.
- Beranda layar penuh dengan adegan gulir, dan animasi di semua halaman.
- Gerakan yang setara di HP: geseran jari, efek yang mengikuti gulir, dan sorotan wajah saat hasil dibaca.
- Tema terang dan gelap. Semua halaman menyesuaikan layar dari 320 piksel sampai layar besar, termasuk HP yang dimiringkan.
- Nama pemilik di kaki setiap halaman dengan tahun yang berganti sendiri, dan pratinjau saat tautan dibagikan.
- Alamat, judul, dan keterangan sendiri untuk tiap halaman, peta situs, dan data terstruktur.
- Bisa dipasang di layar utama HP, dan tampilannya terbuka tanpa internet.
- Pemindai diputus dan diblokir otomatis, dan kiriman dari situs lain ditolak.
- Pemeriksaan keamanan menyeluruh, dengan hasil dan batasnya di [keamanan.md](../keamanan.md).
- Pemeriksaan otomatis setiap push, dan pembuatan image setiap tanda versi.

## Menunggu pemilik

Tidak ada yang menghalangi pemakaian aplikasi. Urut dari yang paling berguna:

1. Mencoba kamera dan foto dari HP sungguhan, Android dan iPhone. Langkahnya di [PANDUAN bagian 7](../PANDUAN.md#setelah-deploy).
2. Mendaftarkan situs ke Google, lihat [PANDUAN bagian 7](../PANDUAN.md#mendaftarkan-ke-google).
3. Memasang pemantau gratis untuk `/api/health`, lihat [PANDUAN bagian 7](../PANDUAN.md#memantau-situs).
4. Mengisi keterangan dan alamat situs di halaman repo GitHub, dan memilih lisensinya. Lihat [A7](fitur-berikutnya.md#a7-lisensi-dan-keterangan-repo).
5. Izin memulai tes performa.

## Belum diuji

- Banyak pengguna sekaligus.
- Kamera HP sungguhan, Safari, dan Firefox.
- Akurasi pada data besar.

## Keputusan yang sudah diambil

| Keputusan | Alasan singkat |
| --- | --- |
| FastAPI menggantikan Streamlit | Kamera langsung tidak berjalan di hosting versi lama |
| Wajah tersimpan hanya di browser | Tidak ada data wajah yang bisa bocor dari server |
| Batas "sama" 0,46 | Batas bawaan 0,363 terlalu longgar pada foto percobaan |
| VPS, bukan Railway | Kapasitasnya cukup dan tidak ada biaya tambahan |
| Image dibuat di GitHub | Memori server kecil dan dipakai bersama aplikasi lain |

Penjelasan lengkapnya ada di [arsitektur.md](../arsitektur.md#keputusan-dan-alasannya).

## Berikutnya

Lihat [fitur-berikutnya.md](fitur-berikutnya.md). Yang paling dekat: C3, menguji di Safari, Firefox, dan HP.
