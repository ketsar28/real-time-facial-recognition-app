# Kode

Tugas tiap berkas ada di [arsitektur.md](../arsitektur.md#tugas-tiap-berkas). Di sini hanya pola yang harus diikuti dan hal yang mudah salah.

## Pola di server

- **Pengaturan** lewat `Settings` di `app/config.py`. Setiap pengaturan baru punya nilai bawaan yang aman dan ditulis di [PANDUAN bagian 4](../PANDUAN.md#4-pengaturan).
- **Pekerjaan berat** masuk antrean: `await run_in_threadpool(request.app.state.queue.run, work)`. Jangan menjalankan model langsung di fungsi `async`, karena seluruh server ikut berhenti.
- **Galat untuk pengguna** memakai `ApiError(status, kode, pesan)`. Pesannya kalimat Indonesia yang memberi tahu harus berbuat apa.
- **Bentuk jawaban** didefinisikan di `app/schemas.py`, supaya `/api/docs` selalu sesuai.
- **Foto** selalu dibuka lewat `load_bgr`. Jangan memakai `cv2.imread` atau `Image.open` langsung, karena pemeriksaan ukuran dan arah foto ada di sana.
- Objek deteksi dan pencocokan OpenCV menyimpan keadaan, jadi pemakaiannya dijaga `Lock`.

## Pola di antarmuka

- Tidak ada framework dan tidak ada langkah build. Berkas di `web/` langsung dipakai browser.
- Elemen dibuat dengan `h()` dari `dom.js`. Jangan memakai `innerHTML`.
- `Content-Security-Policy` melarang gaya dan skrip yang ditulis langsung di HTML. Gaya dinamis dipasang lewat `css: { ... }` di `h()`. Skrip, font, dan gambar dari situs lain juga ditolak, kecuali tampilan `/api/docs` yang versi dan isinya dikunci.
- Dialog memakai `openDialog`, `askName`, dan `confirmAction`. Pesan singkat memakai `toast`.
- Tindakan yang tidak bisa dibatalkan harus lewat `confirmAction`.
- Setiap halaman punya satu berkas dan satu fungsi `setup()` yang dipanggil `main.js`.
- Permintaan ke server hanya lewat `api.js`.
- Tahun hak cipta tidak pernah ditulis tetap. Tulisan `TAHUN` di `index.html` diisi server setiap halaman dibuka memakai waktu WIB, lalu `main.js` mengisinya lagi menurut jam pengunjung untuk salinan tanpa internet.

## Bentuk data tersimpan

IndexedDB `kenali-wajah` versi 1, dengan satu penyimpanan bernama `orang`:

```js
{
  id: "uuid",
  name: "Nama",
  samples: [{ embedding: [/* 128 angka */], thumb: "data:image/jpeg;base64,...", model: "sface-2021dec" }], // paling banyak 5
}
```

Contoh tanpa `model` berasal dari versi 2.0 dan dianggap dari SFace yang sama. Contoh dari model lain dilewati saat mencocokkan. Berkas cadangan memakai bentuk yang sama, dibungkus `{ aplikasi, format, dibuat, orang }`, dan diperiksa seluruhnya di `backup.js` sebelum ada yang disimpan.

Kalau bentuknya berubah, naikkan nomor versi di `people.js` dan ubah data lama di `onupgradeneeded`. Jangan menghapus data pengguna. Pilihan tema disimpan di `localStorage` dengan kunci `tema`.

## Yang harus diubah bersamaan

| Kalau mengubah | Ubah juga |
| --- | --- |
| Batas pencocokan atau daftar ekspresi di `engine.py` | `web/js/format.js`. Test akan gagal kalau berbeda |
| `web/img/contoh-kelompok.jpg` | `web/js/sample.js`, test yang mengharapkan tujuh wajah, dan kedua workflow GitHub |
| `VERSION` di `app/main.py` | `docs/riwayat-versi.md`, bagian "Yang baru" di README, `status.md`, dan tanda git `vX.Y.Z` saat merilis |
| Alamat API baru yang menerima lebih dari satu foto | Batas ukuran di kelas `BodyLimit` dan `client_max_body_size` di nginx |
| Foto contoh `a` atau `b`, atau model pencocokan | Angka di `web/js/sample.js` dan tulisan 0,71 di beranda |
| Foto contoh di `web/img/contoh/` | `web/js/gallery.js` dan [foto-contoh.md](../foto-contoh.md). Test gagal kalau ada berkas yang kurang atau menganggur |
| Alamat baru yang mengandung `/.`, atau berakhiran seperti `.yml` dan `.php` | Daftar pemindai di `infra/nginx.contoh.conf`, karena alamat seperti itu diputus dan pengunjungnya bisa diblokir |
| Halaman baru | `PAGES` di `app/pages.py`, `TITLES` di `main.js`, menu di `index.html`, daftar di `sw.js`, dan test lebar halaman |
| Berkas JavaScript baru | `modulepreload` di `index.html` dan daftar di `sw.js`. Test akan gagal kalau terlewat |
| Isi gambar di `web/img/` | Nama berkasnya, karena browser menyimpannya 30 hari |
| Model pencocokan | `MODEL` di `format.js` |
| Domain | `SITE_URL`, lihat [PANDUAN bagian 4](../PANDUAN.md#4-pengaturan) |
| `infra/compose.yaml`, `infra/nginx.contoh.conf`, atau `infra/fail2ban/` | Salin ke server, karena rilis tidak mengirimnya otomatis |

## Jebakan yang pernah terjadi

| Gejala | Penyebab | Yang dilakukan sekarang |
| --- | --- | --- |
| Versi lama mati setelah pemasangan ulang | OpenCV 5 membuang Haar Cascade dan model Caffe, dan versinya tidak dikunci | Semua versi dikunci |
| Ekspresi salah tanpa galat | Masukan FER+ dibagi 255 | Dikirim 0 sampai 255 |
| 7 orang terhitung 13 di kamera | Wajah bergerak dianggap orang baru | Pelacak memperkirakan gerakan |
| Klik "Simpan nama" hilang | Kartu dibuat ulang saat tombol sedang ditekan | Pembaruan ditunda selama tombol ditekan, dan fokus keyboard dikembalikan |
| Bingkai tertinggal di server | `WORK_CONCURRENCY` bernilai 1 | Diisi 2 |
| Foto PNG 150 KB menghabiskan memori server | Isinya 40 megapiksel, dan disalin beberapa kali saat dibuka | Resolusi dibatasi, warna diubah per potongan, dan foto besar dibuka satu per satu |
| Foto contoh rusak saat internet kembali | Browser melapor "online" sebelum jaringannya siap | `sw.js` mencoba lagi berkas yang belum punya salinan |
| Kamera tidak menyala di HP lewat alamat IP | Browser hanya mengizinkan `https` dan `localhost` | Dicoba di versi yang sudah dideploy |
| Teks tombol mengecil | Penulisan singkat `font` di CSS tidak sah | `font-family`, `font-size`, dan lainnya ditulis terpisah |
| Tes atau `localhost` membuka aplikasi lain | Port yang sama dipakai program lain di IPv6 | Buka lewat `127.0.0.1` |
| Efek kursor tidak ada di HP | HP tidak punya kursor, jadi `:hover` tidak pernah aktif atau malah tertinggal setelah diketuk | Setiap efek kursor punya padanan sentuh, lihat [tampilan.md](tampilan.md#kursor-dan-sentuhan) |
| Tombol terbaca 39,99994 piksel di test | Kartunya sedang bergerak | Ukuran diambil dari `offsetHeight` |
| Saringan orang tidak muncul | Foto selesai dibaca di latar belakang tanpa memperbarui daftar | Daftar foto diperbarui setiap satu foto selesai |
| Skor kecepatan 56 | Beranda digambar terus walau diam, dan fotonya menunggu JavaScript | Lihat [Kecepatan](../arsitektur.md#kecepatan) |
| Pesan `setPreferableTarget` di terminal | Bawaan OpenCV 5 | Diabaikan |
