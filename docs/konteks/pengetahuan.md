# Pengetahuan dasar

Hal yang perlu dipahami sebelum mengubah analisis wajah. Alur lengkapnya ada di [arsitektur.md](../arsitektur.md).

## Istilah

| Istilah | Arti di proyek ini |
| --- | --- |
| Deteksi | Mencari letak wajah. Belum tahu siapa orangnya |
| Titik wajah | Mata kanan, mata kiri, hidung, sudut mulut kanan, sudut mulut kiri. Kanan dan kiri dari sudut pandang orang di foto |
| Meluruskan | Memutar dan memotong wajah supaya letak mata dan mulut selalu sama sebelum dibaca model |
| Ciri | Usia, gender, dan ekspresi |
| Sidik wajah (`embedding`) | 128 angka yang mewakili satu wajah, panjangnya dibuat 1 |
| Kemiripan | Kosinus antara dua sidik wajah, dari -1 sampai 1 |
| Contoh wajah | Satu sidik wajah tersimpan. Satu orang punya paling banyak lima, dan yang tertua diganti |

## Masukan tiap model

Kesalahan di sini tidak menimbulkan galat. Hasilnya hanya menjadi salah, jadi periksa dua kali.

| Model | Ukuran | Warna dan nilai | Keluaran |
| --- | --- | --- | --- |
| YuNet | Mengikuti gambar, sisi terpanjang `DETECT_SIDE` | BGR, 0 sampai 255 | 15 angka per wajah: kotak, lima titik, skor |
| FairFace | 224 x 224, diluruskan dengan lima titik | RGB, dibagi 255, lalu dinormalkan dengan rata-rata dan simpangan ImageNet | Ras (diabaikan), 2 gender, 9 rentang usia |
| FER+ | 64 x 64, dipotong persegi dengan mata mendatar | Abu-abu, **0 sampai 255, tidak dibagi 255** | 8 ekspresi |
| SFace | 112 x 112, dipotong oleh `alignCrop` | BGR, 0 sampai 255 | 128 angka |

Urutan label di `AGE_RANGES`, `GENDERS`, dan `EMOTIONS` mengikuti urutan keluaran model. Jangan diurutkan ulang.

## Angka penting

| Nama | Nilai | Letak | Alasan |
| --- | --- | --- | --- |
| Batas "sama" | 0,46 | `engine.py`, `format.js` | Ada pasangan orang berbeda yang mencapai 0,44 |
| Batas "ragu" | 0,363 | `engine.py`, `format.js` | Batas bawaan SFace |
| Skor wajah minimal | 0,7 | `engine.py` | Di bawah ini tidak dianggap wajah |
| Wajah kecil | kurang dari 40 piksel | `engine.py` | Menampilkan catatan bahwa hasil bisa meleset |
| Menoleh | hidung bergeser lebih dari 0,32 jarak mata | `engine.py` | Sama seperti di atas |
| Gender "kurang yakin" | di bawah 75% | `format.js` | Hanya mengubah tulisan |

Batas 0,46 berasal dari belasan foto awak NASA. Itu pegangan awal, bukan ukuran akurasi. Mengubahnya perlu data yang lebih besar, lihat [fitur-berikutnya.md](fitur-berikutnya.md).

## Batas kemampuan

- Usia bisa meleset satu sampai dua rentang.
- Gender dibaca dari penampilan dan belum tentu sama dengan identitas orangnya.
- Ekspresi bukan perasaan.
- Wajah yang gelap, buram, tertutup masker, atau sangat menoleh sering salah dibaca.
- Orang yang mirip, misalnya saudara kembar, bisa dianggap sama.
- Akurasi untuk wajah orang Indonesia belum pernah diukur di proyek ini.

## Kenapa kamera memakai dua putaran

Mencari letak wajah jauh lebih cepat daripada membaca ciri. Kalau keduanya digabung, bingkai tertinggal dari wajahnya. Karena itu putaran `detect` berjalan sesering mungkin, dan putaran `full` paling cepat setiap 0,6 detik. Karena hasilnya datang pada waktu berbeda, `tracker.js` mencatat letak wajah saat gambar diambil, lalu memasang ciri ke orang yang tepat.

Di server, `WORK_CONCURRENCY` harus minimal 2. Dengan nilai 1, putaran cepat ikut menunggu putaran lengkap dan bingkainya tertinggal.

## Kalau model pencocokan diganti

Sidik wajah dari dua model berbeda tidak bisa dibandingkan. Data tersimpan sekarang **belum mencatat model asalnya**, jadi mengganti SFace membuat semua wajah tersimpan pengguna salah cocok tanpa peringatan. Tambahkan dulu penanda model di data tersimpan, dan minta pengguna menyimpan ulang wajahnya.
