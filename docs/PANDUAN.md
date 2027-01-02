# Panduan lengkap

Dari komputer kosong sampai aplikasi tayang. Ikuti dari atas untuk perangkat baru, atau langsung ke bagian yang dibutuhkan.

- [Ringkasan perintah](#ringkasan-perintah)
- [1. Menyiapkan perangkat baru](#1-menyiapkan-perangkat-baru)
- [2. Menjalankan aplikasi](#2-menjalankan-aplikasi)
- [3. Mencoba dari HP](#3-mencoba-dari-hp)
- [4. Pengaturan](#4-pengaturan)
- [5. Docker](#5-docker)
- [6. Commit dan push](#6-commit-dan-push)
- [7. Deploy](#7-deploy)
- [8. Membatalkan rilis](#8-membatalkan-rilis)
- [9. Kalau ada masalah](#9-kalau-ada-masalah)

## Ringkasan perintah

| Kebutuhan | Perintah |
| --- | --- |
| Memasang paket | `pip install -r requirements-dev.txt` |
| Mengunduh model saja | `python -m app.models` |
| Menjalankan aplikasi | `python -m app` lalu buka <http://localhost:8000> |
| Menjalankan sambil mengubah kode Python | `uvicorn app.main:app --reload` |
| Memeriksa gaya kode | `ruff check .` dan `ruff format .` |
| Semua test Python | `python -m pytest` |
| Test JavaScript | `node --test "tests/js/*.test.js"` |
| Docker | `docker compose up --build` |

## 1. Menyiapkan perangkat baru

| Program | Untuk apa | Unduh |
| --- | --- | --- |
| Git | Mengambil dan mengirim kode | <https://git-scm.com/downloads> |
| Python 3.11 atau lebih baru | Menjalankan aplikasi | <https://www.python.org/downloads> |
| Google Chrome | Hanya untuk test antarmuka | <https://www.google.com/chrome> |
| Node.js 22 atau lebih baru | Hanya untuk test JavaScript | <https://nodejs.org> |
| Docker Desktop | Hanya kalau mau memakai Docker | <https://www.docker.com/products/docker-desktop> |

Saat memasang Python di Windows, centang **Add python.exe to PATH**.

```bash
git clone https://github.com/ketsar28/real-time-facial-recognition-app.git
cd real-time-facial-recognition-app
python -m venv .venv
```

Aktifkan lingkungannya. Langkah ini diulang setiap kali membuka terminal baru:

```bash
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS dan Linux
```

Lalu pasang paketnya:

```bash
pip install -r requirements-dev.txt
```

Kalau hanya ingin menjalankan tanpa test, cukup `requirements.txt`.

## 2. Menjalankan aplikasi

```bash
python -m app
```

Pertama kali, empat model (sekitar 160 MB) diunduh ke folder `models/` dan dicocokkan checksum-nya. Setelah itu aplikasi menyala dalam beberapa detik.

Buka <http://localhost:8000>, lalu tekan **Nyalakan kamera** dan izinkan akses kamera.

Berkas di `web/` tidak perlu di-build. Setelah mengubahnya, cukup muat ulang halaman. Perubahan kode Python perlu dijalankan ulang, atau pakai `uvicorn app.main:app --reload`.

## 3. Mencoba dari HP

Browser hanya memberi izin kamera di alamat `https` atau `localhost`. Membuka `http://192.168.x.x:8000` dari HP tetap bisa untuk halaman Foto dan Bandingkan, tetapi kameranya tidak akan menyala. Untuk mencoba kamera di HP, pakai versi yang sudah dideploy dengan https.

## 4. Pengaturan

Semua pengaturan lewat environment variable dan semuanya opsional. Tidak ada kunci rahasia di proyek ini.

| Nama | Bawaan | Arti |
| --- | --- | --- |
| `PORT` | `8000` | Port server. Diisi otomatis oleh Railway |
| `HOST` | `127.0.0.1` | Isi `0.0.0.0` supaya bisa dibuka dari perangkat lain. Di Docker sudah diatur |
| `MODEL_DIR` | `models` | Folder model |
| `SITE_URL` | `https://visage.ketsarali.my.id` | Alamat situs untuk peta situs dan pratinjau tautan. Ubah bila domainnya diganti |
| `MAX_UPLOAD_MB` | `10` | Batas ukuran satu foto |
| `MAX_FACES` | `30` | Batas wajah yang dibaca per foto, yang terbesar didahulukan |
| `DETECT_SIDE` | `1024` | Sisi terpanjang gambar saat mencari wajah. Lebih besar berarti wajah kecil lebih mudah ditemukan, tetapi lebih lambat |
| `WORK_CONCURRENCY` | `2` | Analisis yang berjalan bersamaan. Samakan dengan jumlah CPU server |
| `WORK_MAX_WAITING` | `16` | Permintaan yang boleh mengantre sebelum dijawab "server sedang ramai" |
| `WORK_QUEUE_TIMEOUT` | `10` | Lama menunggu giliran, dalam detik |
| `MODEL_THREADS` | `2` | Thread CPU per analisis |

Contoh di PowerShell:

```powershell
$env:PORT = "9000"; python -m app
```

## 5. Docker

```bash
docker compose up --build        # jalankan, lalu buka http://localhost:8000
docker compose up --build -d     # jalankan di latar belakang
docker compose logs -f           # lihat catatan server
docker compose down              # hentikan
```

Model diunduh saat build dan disimpan di dalam image, jadi container langsung siap tanpa mengunduh apa pun. Aplikasi berjalan tanpa akses root dan tanpa izin menulis ke disk.

## 6. Commit dan push

Atur identitas sekali per folder, dengan email yang terdaftar di GitHub:

```bash
git config user.name "Nama Lengkap"
git config user.email "email@contoh.com"
```

Sebelum push:

```bash
ruff check . && ruff format --check .
python -m pytest
node --test "tests/js/*.test.js"
git push origin main
```

Hasil pemeriksaan otomatis terlihat di tab **Actions** di GitHub.

## 7. Deploy

Aplikasi butuh server yang bisa menjalankan Docker, bukan hosting statis. Memori yang terpakai sekitar 300 MB, jadi siapkan minimal 512 MB, dan lebih aman 1 GB. Alamatnya harus https supaya kamera bisa menyala.

### VPS

Aplikasi berada di folder `~/kenali-wajah` di VPS, berjalan di port 3200 yang hanya bisa diakses nginx. Image dibuat dan diuji di GitHub, lalu server tinggal mengunduhnya. Batas CPU dan memori di `infra/compose.yaml` menjaga supaya aplikasi lain di server yang sama tidak terganggu.

**Merilis versi baru:**

1. Ubah `VERSION` di `app/main.py`, misalnya menjadi `2.0.1`, catat perubahannya di [riwayat-versi.md](riwayat-versi.md) dan bagian "Yang baru" di README, lalu commit dan push.
2. Beri tanda versi yang sama:

   ```bash
   git tag v2.0.1
   git push origin v2.0.1
   ```

3. Tunggu pekerjaan **Rilis** di tab **Actions** selesai, sekitar dua menit.
4. Di server:

   ```bash
   cd ~/kenali-wajah
   echo "WAJAH_TAG=2.0.1" > .env
   sudo docker compose pull
   sudo docker compose up -d --wait
   ```

Kalau `infra/compose.yaml` ikut berubah, salin dulu dari laptop: `scp infra/compose.yaml ubuntu@ALAMAT-SERVER:kenali-wajah/compose.yaml`.

**Memasang dari awal di server baru** (perlu Docker, nginx, certbot, dan fail2ban):

1. Arahkan domain ke alamat IP server dengan catatan DNS jenis `A`.
2. Buat folder `~/kenali-wajah`, salin `infra/compose.yaml` ke dalamnya, lalu ikuti langkah 4 di atas.
3. Salin `infra/nginx.contoh.conf` ke `/etc/nginx/sites-available/NAMA-DOMAIN` dan ganti `DOMAIN` di dalamnya. Lalu:

   ```bash
   sudo ln -s /etc/nginx/sites-available/NAMA-DOMAIN /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   sudo certbot --nginx -d NAMA-DOMAIN --redirect
   ```

4. Pasang pemblokir pemindai. Salin `infra/fail2ban/filter.conf` ke `/etc/fail2ban/filter.d/kenali-wajah.conf` dan `infra/fail2ban/jail.conf` ke `/etc/fail2ban/jail.d/kenali-wajah.conf`, lalu:

   ```bash
   sudo fail2ban-client -t && sudo fail2ban-client reload
   ```

**Melihat dan membuka blokir:**

```bash
sudo fail2ban-client status kenali-wajah
sudo fail2ban-client set kenali-wajah unbanip ALAMAT-IP
```

**Melihat keadaan:**

```bash
cd ~/kenali-wajah
sudo docker compose ps
sudo docker compose logs --tail 50
sudo docker stats --no-stream
```

### Railway

Bisa dipakai sebagai pilihan lain. Railway membaca `Dockerfile` secara otomatis. Isi **Healthcheck Path** dengan `/api/health`, tekan **Generate Domain** di bagian **Networking**, dan hapus **Start Command** lama kalau masih berisi `streamlit run ...`.

### Setelah deploy

1. Buka `/api/health`, jawabannya harus `"status": "ok"`.
2. Di halaman Foto, tekan **Coba dengan foto contoh**. Harus ditemukan tujuh wajah.
3. Nyalakan kamera dari HP dan laptop.

### Mendaftarkan ke Google

Cukup sekali, oleh pemilik domain:

1. Buka [Google Search Console](https://search.google.com/search-console) dan tambahkan `https://visage.ketsarali.my.id` dengan jenis **URL prefix**, atau `ketsarali.my.id` dengan jenis **Domain**.
2. Ikuti cara verifikasinya. Untuk jenis Domain, tambahkan catatan `TXT` yang diberikan Google di pengaturan DNS.
3. Di menu **Sitemaps**, kirim `sitemap.xml`.
4. Di **URL Inspection**, masukkan alamat beranda lalu tekan **Request indexing**.

Hasilnya biasanya baru terlihat setelah beberapa hari sampai beberapa minggu.

### Memantau situs

Supaya ada kabar kalau situsnya mati. Cukup sekali, oleh pemilik:

1. Buat akun di layanan pemantau yang punya paket gratis, misalnya [UptimeRobot](https://uptimerobot.com).
2. Tambahkan pemantau jenis HTTP dengan alamat `https://visage.ketsarali.my.id/api/health`.
3. Pilih email sebagai tujuan pemberitahuannya.

## 8. Membatalkan rilis

Di server, kembalikan nomor versi yang lama di `.env`, lalu jalankan `sudo docker compose up -d --wait`. Image versi sebelumnya masih tersimpan di GitHub.

Untuk membatalkan kodenya juga:

```bash
git revert <kode-commit>
git push origin main
```

## 9. Kalau ada masalah

| Gejala | Penyebab dan solusi |
| --- | --- |
| `Model belum ada` | Jalankan `python -m app.models` |
| `checksum tidak cocok` | Unduhan terpotong. Jalankan ulang `python -m app.models` |
| `No module named ...` | Lingkungan belum aktif. Ulangi langkah aktivasi di bagian 1 |
| Port sudah dipakai | Ganti port: `$env:PORT = "9000"` di PowerShell, atau `PORT=9000 python -m app` di macOS dan Linux |
| Kamera tidak menyala | Pastikan alamatnya `https` atau `localhost`, izin kamera di browser sudah diberikan, dan kamera tidak sedang dipakai aplikasi lain |
| Tulisan "Server ramai" sering muncul | CPU server kurang. Turunkan `DETECT_SIDE` ke `640`, atau naikkan paket server |
| Wajah tersimpan hilang | Datanya mengikuti browser. Mode samaran, browser lain, atau pembersihan data situs membuatnya kosong |
| Peringatan `setPreferableTarget` di terminal | Pesan bawaan OpenCV 5, tidak berpengaruh |
