# Tampilan dan bahasa

Semua gaya ada di `web/css/app.css`. Pakai variabel dan kelas yang sudah ada sebelum membuat yang baru.

## Gagasan utama

Pemilik menginginkan tampilan yang modern dan hidup. Halaman yang diam dan hanya berisi kotak serta teks dianggap membosankan.

Kamera atau foto adalah isi utama, dan sisanya mendukung. Gambar di kiri, hasil di kanan, lalu bertumpuk di layar kecil. Tanda khasnya adalah empat sudut bingkai di sekitar wajah. Bentuk yang sama dipakai di menu, area unggah, dan halaman kosong.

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
| `hero`, `story`, `closing` | Bagian beranda yang memenuhi lebar layar |
| `drop`, `drop-hero` | Area unggah |
| `face`, `mood-bar`, `mood-table` | Kartu hasil satu wajah, dibuat oleh `faceCard` |
| `dialog`, `toast`, `veil` | Lapisan di atas halaman |
| `row`, `stack` | Menyusun ke samping atau ke bawah |
| `hint`, `problem`, `notice`, `empty` | Keterangan, galat, dan keadaan kosong |

Font Hanken Grotesk disimpan di `web/fonts/`. Font dari situs lain ditolak oleh pengaturan keamanan.

## Gerakan

Semua gerakan bercerita tentang hal yang sama: wajah dicari, dikunci, lalu dibaca. Gerakan baru sebaiknya memakai salah satu dari ini.

| Gerakan | Kapan | Letak |
| --- | --- | --- |
| Sapuan cahaya | Gambar sedang dibaca | `drawSweep` di `draw.js` |
| Bingkai mengunci | Wajah baru ditemukan | Nilai `lock` di `drawFaces` |
| Kotak penyamar | Wajah ditutup sebelum dibagikan, tanpa gerakan | `cover` di `blur.js` |
| Titik wajah | Wajah sedang diikuti | `drawPoints` di `draw.js` |
| Kartu naik berurutan | Hasil baru datang | Pilihan `enter` di `faceCard` |
| Angka berjalan | Nilai kemiripan | `countUp` di `motion.js` |
| Muncul saat digulir | Isi halaman panjang | Atribut `data-reveal` |
| Peralihan halaman dan tema | Berpindah | `transition` di `motion.js` |

### Kursor dan sentuhan

HP tidak punya kursor. Setiap efek yang muncul saat ditunjuk harus punya padanan sentuh dari tabel ini.

| Di komputer | Di HP | Letak |
| --- | --- | --- |
| Wajah di foto pembuka ditunjuk | Wajahnya diketuk, atau fotonya digeser ke wajah di sebelahnya | `swipe` di `touch.js`, `hero.js` |
| Foto contoh, pasangan, dan area unggah bergerak saat ditunjuk | Bergerak saat melewati tengah layar | `whenNear` memberi kelas `near` |
| Cahaya area unggah mengikuti kursor | Mengikuti jari | `main.js` |
| Kartu ditunjuk, wajahnya disorot di foto | Fotonya menempel di atas, dan sorotannya mengikuti kartu yang sedang dibaca | `follow` di `photos.js` |
| Tombol berubah warna saat ditunjuk | Tombol mengecil sedikit saat ditekan | `:active` di `app.css` |
| Foto lain dipilih dari deretan | Deretan, atau geser fotonya | `step` di `photos.js` |

- Perubahan warna saat ditunjuk ditulis di dalam `@media (hover: hover)`, supaya tidak tertinggal setelah diketuk.
- Elemen yang bisa digeser diberi `touch-action: pan-y pinch-zoom`, supaya gulir dan cubit tetap jalan.
- Kalimat yang menyebut kursor atau keyboard ditulis dua kali, dengan kelas `by-mouse` dan `by-touch`.

### Aturan gerakan

- Pakai `transform`, `opacity`, `clip-path`, atau kanvas, tanpa library.
- Putaran gambar memakai `loop` dan harus berhenti bila tidak terlihat, atau bila tidak ada lagi yang berubah. Adegan beranda berhenti saat kamera menyala.
- Tanyakan `calm()` sebelum menganimasikan dengan JavaScript. Bila benar, tampilkan langsung keadaan akhirnya.
- Kartu kamera dibuat ulang beberapa kali per detik. Hanya kartu wajah baru yang boleh diberi `enter`, supaya tidak berkedip.

## Ukuran layar

| Layar | Susunan |
| --- | --- |
| Lebar di atas 1000 piksel | Gambar di kiri, hasil di kanan |
| Lebar sampai 1000 piksel | Satu kolom, hasil di bawah gambar |
| Tegak, lebar sampai 1100 piksel | Adegan gulir: gambar di atas, teks di bawah |
| Lebar sampai 760 piksel | Menu pindah ke bawah layar |
| Lebar sampai 420 piksel | Tombol berbagi baris, isian nama disusun ke bawah |
| Tinggi sampai 500 piksel | HP dimiringkan: menu tetap di atas, gambar dan hasil bersebelahan |

- Tinggi bilah atas ada di variabel `--bar`, dan menu bawah di `--menu`. Pakai keduanya, jangan menulis angkanya langsung.
- Jarak tepi `--gap` sudah memperhitungkan lekukan kamera di HP.
- Teks di kanvas diberi batas lebar lewat pilihan `room` pada `say()` di `story.js`, supaya mengecil dan tidak terpotong.
- Periksa halaman dalam keadaan terisi, bukan hanya kosong: ada foto, ada nama panjang, dan kamera menyala.

## Yang harus dijaga

- Tidak ada geser ke samping dari lebar 320 piksel ke atas, tegak maupun miring.
- Tombol "Nyalakan kamera" terlihat tanpa menggulir di semua ukuran.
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
- Istilah tetap: wajah tersimpan, contoh wajah, ekspresi, usia, gender. Hindari `embedding`, `deteksi`, dan `model` di luar halaman Tentang. Judul dan keterangan untuk mesin pencari boleh memakai "deteksi wajah", karena itu yang dicari orang.
