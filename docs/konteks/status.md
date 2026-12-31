# Status proyek

Diperbarui 31 Desember 2026.

## Keadaan sekarang

| Hal | Keadaan |
| --- | --- |
| Versi | 2.0.0, dengan tampilan baru di `main` yang belum dirilis |
| Cabang | Hanya `main` |
| Server | Berjalan di VPS, versi 2.0.0. Belum bisa dibuka lewat domain |
| Test | 91 test Python dan 18 test JavaScript, dijalankan GitHub setiap push |

## Yang sudah jadi

- Kamera langsung dengan pelacakan banyak wajah, usia, gender, ekspresi, nama, dan grafik 60 detik.
- Foto sampai 20 sekaligus, dengan unduhan gambar dan CSV.
- Membandingkan dua foto.
- Wajah tersimpan di browser, sampai lima contoh per orang.
- REST API dengan dokumentasi yang bisa dicoba.
- Beranda layar penuh dengan adegan gulir, dan animasi di semua halaman.
- Tema terang dan gelap, tampilan HP sampai laptop.
- Pemeriksaan otomatis setiap push, dan pembuatan image setiap tanda versi.

## Menunggu pemilik

1. Catatan DNS `A` untuk `wajah.ketsarali.my.id`, atau nama domain lain. Setelah itu https dipasang dan kamera dicoba dari HP.
2. Izin memulai tes performa.
3. Pilihan lisensi repo.

## Belum diuji

- Banyak pengguna sekaligus.
- Kamera HP sungguhan, Safari, dan Firefox.
- Akurasi pada data besar.
- https di domain akhirnya.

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

Lihat [fitur-berikutnya.md](fitur-berikutnya.md). Yang paling dekat: A1 sampai A6.
