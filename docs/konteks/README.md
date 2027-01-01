# Konteks proyek Kenali Wajah

Mulai dari sini bila baru pertama kali membuka proyek ini, atau melanjutkannya setelah lama berhenti.

**Kalimat pembuka saat menyerahkan pekerjaan.** Salin, lalu tulis permintaannya di bagian akhir:

> Baca `docs/konteks/README.md`, lalu `aturan.md` dan `status.md` di folder yang sama. Baca berkas lain di folder itu sesuai pekerjaannya. Ikuti aturannya. Setelah itu kerjakan: ...

Contoh permintaan yang lebih lengkap ada di [contoh-permintaan.md](contoh-permintaan.md).

## Proyek ini dalam satu paragraf

Kenali Wajah adalah aplikasi web yang membaca wajah dari kamera atau foto: letak wajah, perkiraan usia dan gender, ekspresi, serta nama orang yang sudah disimpan. Satu server Python (FastAPI) melayani antarmuka dan API. Antarmukanya HTML, CSS, dan JavaScript tanpa framework dan tanpa proses build. Tidak ada database, login, maupun kunci rahasia. Server tidak menyimpan foto, dan nama orang hanya tersimpan di browser pengguna.

## Isi folder ini

| Berkas | Isi | Dibaca saat |
| --- | --- | --- |
| [aturan.md](aturan.md) | Hal yang tidak boleh dilanggar dan cara kerja yang diminta pemilik | Selalu |
| [status.md](status.md) | Yang sudah jadi, yang belum diuji, dan yang menunggu pemilik | Selalu |
| [pengetahuan.md](pengetahuan.md) | Cara kerja model, arti angka, dan batas kemampuannya | Sebelum menyentuh analisis atau pencocokan wajah |
| [kode.md](kode.md) | Pola kode, bentuk data, dan jebakan yang pernah terjadi | Sebelum mengubah kode |
| [resep.md](resep.md) | Langkah untuk pekerjaan yang berulang, dari menambah halaman sampai merilis | Saat mengerjakannya |
| [tampilan.md](tampilan.md) | Warna, komponen, dan gaya bahasa | Sebelum mengubah tampilan atau tulisan |
| [fitur-berikutnya.md](fitur-berikutnya.md) | Kekurangan yang diketahui dan rencana fitur, lengkap dengan ukuran selesainya | Saat memilih atau memulai fitur |
| [contoh-permintaan.md](contoh-permintaan.md) | Permintaan siap salin untuk berbagai pekerjaan | Saat menyerahkan pekerjaan |

## Dokumen lain

| Dokumen | Isi |
| --- | --- |
| [README utama](../../README.md) | Daftar fitur dan teknologi |
| [Panduan lengkap](../PANDUAN.md) | Memasang, menjalankan, pengaturan, merilis, membatalkan rilis |
| [Teknologi](../teknologi.md) | Semua paket, model, dan layanan yang dipakai, beserta versi, lisensi, dan alasannya |
| [Arsitektur](../arsitektur.md) | Alur data, tugas tiap berkas, dan alasan keputusan |
| [API](../api.md) | Alamat, isian, jawaban, dan galat |
| [Riwayat versi](../riwayat-versi.md) | Yang berubah di setiap versi |
| [Keamanan](../keamanan.md) | Penjagaan, batas, dan pemeriksaan otomatisnya |
| [Pengujian](../pengujian.md) | Cakupan test dan cara menjalankannya |

## Menjaga folder ini tetap benar

- Perbarui `status.md` setiap selesai satu pekerjaan, dan `docs/teknologi.md` setiap ada paket, model, atau layanan yang berubah.
- Fitur yang sudah jadi dipindahkan dari `fitur-berikutnya.md` ke `status.md`.
- Setiap versi baru dicatat di `docs/riwayat-versi.md` dan di bagian "Yang baru" pada README utama.
- Aturan baru dari pemilik ditulis di `aturan.md`, jebakan baru di `kode.md`.
- Jangan menyalin isi dokumen lain ke sini. Cukup beri tautannya.
- Folder ini ikut ke GitHub dan bisa dibaca siapa saja. Jangan menulis kata sandi, alamat IP server, atau data pribadi.
