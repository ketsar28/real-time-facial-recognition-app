# Arsitektur

Satu server Python melayani antarmuka dan API sekaligus. Tidak ada database. Server tidak mengingat apa pun di antara dua permintaan.

```mermaid
flowchart LR
  subgraph Browser
    UI[Kamera dan foto]
    DB[(Wajah tersimpan<br>IndexedDB)]
    M[Pencocokan nama]
  end
  subgraph Server
    API[FastAPI] --> Q[Antrean]
    Q --> D[YuNet<br>letak wajah]
    D --> F[FairFace<br>usia dan gender]
    D --> E[FER+<br>ekspresi]
    D --> S[SFace<br>128 angka]
  end
  UI -- JPEG --> API
  API -- JSON --> UI
  UI --> M
  DB --> M
```

## Perjalanan satu foto

1. Browser membuat ulang foto sebagai JPEG dengan sisi terpanjang 2000 piksel. Arah foto dibetulkan, dan data lokasi yang menempel di foto ikut hilang.
2. Server menolak kiriman yang terlalu besar sebelum membaca isinya, lalu memeriksa format dan resolusinya.
3. YuNet mencari wajah pada salinan yang dikecilkan. Letaknya dikembalikan ke ukuran asli.
4. Setiap wajah diluruskan memakai lima titik wajah, lalu dibaca oleh FairFace dan FER+ dari gambar beresolusi penuh.
5. Bila diminta, SFace mengubah wajah menjadi 128 angka.
6. Jawaban dikirim sebagai JSON dan gambarnya dibuang. Pencocokan dengan daftar tersimpan dilakukan di browser.

## Kamera langsung

Membaca usia dan ekspresi jauh lebih lama daripada mencari letak wajah. Karena itu ada dua putaran yang berjalan berdampingan di `web/js/camera.js`:

- **Putaran cepat** mengirim gambar dengan `mode=detect` dan hanya memperbarui letak bingkai.
- **Putaran lengkap** mengirim gambar dengan `mode=full` paling cepat setiap 0,6 detik, atau langsung saat ada wajah baru.

Masing-masing hanya punya satu permintaan pada satu waktu, jadi kecepatannya menyesuaikan sendiri dengan server dan koneksi. `web/js/tracker.js` menyambung hasilnya: mengenali wajah yang sama di gambar berikutnya, memperkirakan gerakannya, memasang ciri yang datang terlambat ke orang yang tepat, dan merata-ratakan nilai supaya tulisan tidak berkedip.

## Tugas tiap berkas

| Berkas | Tugas |
| --- | --- |
| `app/main.py` | Alamat API, header keamanan, batas ukuran, dan pesan galat |
| `app/pages.py` | Judul, keterangan, dan alamat tiap halaman, peta situs, dan `robots.txt` |
| `app/engine.py` | Mesin analisis dan batas pencocokan |
| `app/models.py` | Daftar model, pengunduh, dan pemeriksaan checksum |
| `app/imageio.py` | Membaca foto dengan aman |
| `app/capacity.py` | Antrean supaya server tidak kelebihan beban |
| `app/schemas.py` | Bentuk jawaban API |
| `app/config.py` | Pengaturan dari environment variable |
| `web/js/main.js` | Perpindahan halaman, tema, dan pembagian foto yang diseret atau ditempel |
| `web/js/camera.js`, `photos.js`, `compare.js`, `saved.js` | Satu berkas untuk tiap halaman |
| `web/js/motion.js` | Gerakan bersama: peralihan halaman, angka berjalan, dan muncul saat digulir |
| `web/js/hero.js`, `story.js` | Pembuka beranda dan adegan gulir perjalanan satu wajah |
| `web/js/sample.js` | Hasil analisis foto contoh untuk beranda, supaya server tidak dipanggil |
| `web/js/gallery.js` | Daftar foto contoh, pasangan contoh, dan galerinya |
| `web/js/tracker.js` | Pelacakan wajah dan riwayat ekspresi |
| `web/js/people.js`, `backup.js` | Penyimpanan wajah di IndexedDB, serta cadangan dan pemulihannya |
| `web/js/blur.js` | Menyamarkan wajah sebelum foto dibagikan |
| `web/sw.js`, `manifest.json` | Pemasangan di layar utama dan tampilan tanpa internet |
| `web/js/draw.js`, `cards.js` | Bingkai di atas gambar, dan kartu hasil |
| `web/js/files.js` | Memilih, menyeret, menempel, dan mengunduh berkas |
| `web/js/format.js` | Label, pencocokan nama, dan CSV |

Kalau menambah ekspresi atau mengubah batas pencocokan, ubah `app/engine.py` dan `web/js/format.js` bersamaan. Test akan gagal kalau keduanya berbeda.

## Keputusan dan alasannya

**FastAPI menggantikan Streamlit.** Kamera langsung di versi lama memakai Streamlit-WebRTC, yang tidak berjalan di hosting cloud, jadi versi online hanya bisa menerima unggahan. Sekarang browser mengirim gambar lewat permintaan HTTP biasa, sehingga kamera langsung berjalan di mana saja asal alamatnya https. API-nya juga bisa dipakai aplikasi lain.

**Semua model diganti kecuali FER+.** OpenCV 5 tidak lagi mendukung Haar Cascade dan model Caffe yang dipakai versi lama, dan versi OpenCV-nya tidak dikunci, sehingga versi lama gagal dijalankan setelah OpenCV 5 rilis. Versi online lama juga mengirim potongan 96 x 96 ke model usia dan gender yang membutuhkan 227 x 227, dan membagi masukan FER+ dengan 255 padahal model itu dilatih dengan nilai 0 sampai 255.

**Batas "orang yang sama" adalah 0,46.** Bawaan SFace adalah 0,363. Pada belasan foto awak NASA, orang yang sama umumnya bernilai 0,48 sampai 0,81, tetapi ada pasangan orang berbeda yang mencapai 0,44. Nilai 0,363 sampai 0,46 ditampilkan sebagai "belum bisa dipastikan". Beberapa pasangan orang yang sama juga jatuh di bawah 0,46, terutama bila sudut atau cahayanya jauh berbeda. Sampelnya kecil, jadi angka ini pegangan awal, bukan ukuran akurasi.

**Wajah tersimpan ada di browser.** Data wajah termasuk data pribadi yang sensitif. Dengan menyimpannya di perangkat pengguna, server tidak punya apa pun yang bisa bocor. Akibatnya daftar itu tidak ikut pindah ke perangkat lain.

**Keluaran ras dari FairFace tidak dipakai.** Model itu menghasilkannya, tetapi nilainya tidak dibaca dan tidak dikirim.

**Animasi tanpa library.** Adegan beranda digambar di kanvas, dan peralihan halaman memakai kemampuan bawaan browser. Browser yang belum mendukungnya tetap berpindah halaman seperti biasa. Adegan berhenti begitu kamera menyala atau berandanya tidak terlihat, jadi tidak berebut tenaga dengan pembacaan wajah.

**Tanpa framework antarmuka.** Halamannya sedikit dan logikanya berpusat pada kamera dan kanvas. Tanpa proses build, proyek ini cukup dijalankan dengan Python.

**Setiap halaman punya alamat sendiri.** Dulu semuanya di `/#foto` dan sejenisnya, yang dianggap mesin pencari sebagai satu halaman. Sekarang server mengirim `web/index.html` yang sama dengan judul, keterangan, dan bagian tampil yang berbeda untuk tiap alamat. Isinya terlihat tanpa menunggu JavaScript, dan perpindahan halaman tetap tanpa muat ulang. Tautan lama tetap berfungsi.

**Perbandingan dihitung di browser.** Halaman Bandingkan meminta 128 angka tiap wajah sekali saja, sehingga mengganti pilihan wajah tidak perlu bertanya ke server lagi. `/api/compare` tetap tersedia untuk pemakai API.

## Kecepatan

- Foto pembuka langsung ada di HTML dan memakai WebP. Foto adegan gulir baru dimuat saat pengunjung mulai menggulir.
- Penggambaran beranda berhenti saat bingkainya diam, dan berhenti sepenuhnya bila tidak terlihat atau kamera menyala.
- Berkas JavaScript dimuat bersamaan lewat `modulepreload`, tidak menunggu satu sama lain.
- Teks dikompresi. Font disimpan browser selama setahun dan gambar selama 30 hari. Kalau isi gambar diganti, ganti juga nama berkasnya.
- Galeri contoh memakai gambar kecil yang baru dimuat saat terlihat. Foto utuhnya diunduh saat dipilih.

Hasil Lighthouse untuk beranda dengan simulasi HP, 31 Desember 2026:

| Ukuran | 2.1.0 | 2.2.0 |
| --- | --- | --- |
| Data yang diunduh | 652 KB | 297 KB |
| Gambar utama tampil (LCP) | 2,9 detik | 2,1 sampai 2,8 detik |
| SEO, aksesibilitas, praktik terbaik | 100, 100, 100 | 100, 100, 100 |
| Skor kecepatan | 56 | 61 sampai 67 |

Skor kecepatannya diukur di laptop yang sedang sibuk, jadi lebih rendah dari keadaan sebenarnya: waktu tersendat (TBT) berubah antara 870 dan 9.810 ms untuk halaman yang sama, padahal waktu CPU yang dipakai halaman hanya sekitar 0,3 detik. Untuk angka yang lebih tepat, ukur di [PageSpeed Insights](https://pagespeed.web.dev/).

## Keamanan

- Jenis dan resolusi foto diperiksa dari isinya, bukan dari nama berkas.
- `Content-Security-Policy` hanya mengizinkan skrip, gaya, dan font dari situs sendiri. Pengecualian hanya untuk `/api/docs`.
- Nama yang diketik pengguna dipasang sebagai teks, tidak pernah sebagai HTML, dan isi CSV diamankan dari rumus Excel.
- Galat tak terduga dicatat di server. Pengguna hanya menerima pesan umum.
- API tidak memakai login. Antrean mencegah server kelebihan beban, dan contoh pengaturan nginx di `infra/` membatasi jumlah permintaan per alamat IP. Aplikasinya sendiri tidak punya pembatas per orang, jadi pasang pembatas serupa bila memakai hosting lain.
