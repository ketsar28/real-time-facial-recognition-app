# Contoh permintaan

Salin salah satu, ganti bagian berhuruf besar, lalu kirim ke asisten coding yang dipakai. Asisten itu harus bisa membuka folder proyek. Kalau tidak bisa, lampirkan isi `docs/konteks/` beserta berkas kode yang terkait.

## Pembuka

Selalu ditaruh di awal percakapan baru:

> Baca `docs/konteks/README.md`, `aturan.md`, dan `status.md`, lalu berkas lain di folder itu yang sesuai dengan pekerjaannya. Ikuti aturannya. Sebelum mulai, sebutkan dalam beberapa kalimat apa yang akan diubah dan berkas mana saja.

## Mengerjakan fitur dari daftar

> Kerjakan **NOMOR** dari `docs/konteks/fitur-berikutnya.md`. Ikuti bagian "Selesai bila" sebagai ukurannya. Tambahkan test, jalankan semua test, perbarui dokumen, lalu commit per hal dan push ke `main`. Jangan merilis ke server dulu.

## Menambah fitur yang belum ada di daftar

> Saya mau fitur: **JELASKAN**. Pemakainya **SIAPA**, dan contoh pemakaiannya **CONTOH**. Periksa dulu apakah bertentangan dengan `aturan.md` atau bagian "Sengaja tidak dibuat". Kalau aman, tulis rencananya di `fitur-berikutnya.md`, lalu kerjakan.

## Memperbaiki masalah

> Ada masalah: **GEJALA**. Terjadi di **HALAMAN**, dengan **PERANGKAT DAN BROWSER**. Yang saya harapkan: **HASIL YANG BENAR**. Ikuti "Mencari penyebab masalah" di `resep.md`. Cari penyebabnya dulu, tulis test yang gagal karena masalah itu, baru perbaiki.

## Mengubah tampilan

> Perbaiki tampilan **HALAMAN**: **YANG KURANG**. Ikuti `docs/konteks/tampilan.md`. Periksa di lebar 320, 390, 768, dan 1280 piksel, terang dan gelap. Jangan menambah ikon.

## Memeriksa sebelum rilis

> Periksa perubahan sejak tanda versi terakhir. Cari kesalahan, janji privasi yang terlanggar, dan dokumen yang tertinggal. Jangan mengubah apa pun dulu. Urutkan temuannya dari yang paling penting.

## Merilis

> Rilis versi **NOMOR** dengan mengikuti "Merilis" di `resep.md`. Setelah itu periksa `/api/health`, foto contoh, dan situs lain di server yang sama. Kalau ada yang tidak normal, kembalikan ke versi sebelumnya dan laporkan.

## Menutup percakapan

> Perbarui `docs/konteks/status.md` dengan yang sudah selesai, yang belum diuji, dan langkah berikutnya, supaya percakapan baru bisa melanjutkan.

## Supaya hasilnya bagus

- Satu permintaan untuk satu pekerjaan.
- Sebutkan hasil yang diinginkan, bukan hanya "perbaiki".
- Lampirkan tangkapan layar untuk masalah tampilan.
- Jangan menempelkan kata sandi, kunci, atau isi `.env`.
