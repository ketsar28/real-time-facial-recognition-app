# API

Semua jawaban berbentuk JSON. Tidak perlu kunci atau login. Dokumentasi yang bisa langsung dicoba ada di `/api/docs`.

| Metode | Alamat | Kegunaan |
| --- | --- | --- |
| `POST` | `/api/analyze` | Membaca semua wajah di satu foto |
| `POST` | `/api/compare` | Membandingkan wajah di dua foto |
| `GET` | `/api/info` | Batas, daftar ekspresi, dan model yang dipakai |
| `GET` | `/api/health` | Memeriksa server |

Foto dikirim sebagai `multipart/form-data`. Format yang diterima: JPG, PNG, WebP, dan BMP, paling besar 10 MB dan 25 megapiksel (WebP 12 megapiksel), dengan sisi terpanjang 16.000 piksel.

## POST /api/analyze

| Isian | Letak | Keterangan |
| --- | --- | --- |
| `file` | form | Foto, wajib |
| `mode` | query | `full` (bawaan) membaca semuanya. `detect` hanya mencari letak wajah dan jauh lebih cepat |
| `embedding` | query | `true` untuk menyertakan 128 angka yang bisa dipakai mencocokkan wajah |

```bash
curl -F "file=@foto.jpg" "http://localhost:8000/api/analyze?embedding=true"
```

```json
{
  "image": { "width": 1600, "height": 1203 },
  "faces": [
    {
      "box": { "x": 396.9, "y": 430.2, "width": 121.1, "height": 155.4 },
      "landmarks": [[431.2, 490.5], [486.7, 488.9], [460.1, 520.3], [437.8, 548.6], [483.5, 547.2]],
      "score": 0.95,
      "notes": [],
      "age": { "label": "30-39", "min": 30, "max": 39, "confidence": 0.47 },
      "gender": { "label": "wanita", "confidence": 0.9965 },
      "emotion": {
        "label": "senang",
        "confidence": 0.9999,
        "scores": { "netral": 0.0001, "senang": 0.9999, "kaget": 0, "sedih": 0, "marah": 0, "jijik": 0, "takut": 0, "meremehkan": 0 }
      },
      "embedding": [0.0123, -0.0456]
    }
  ],
  "duration_ms": 612
}
```

Angka di contoh ini hanya ilustrasi, dan `embedding` disingkat.

- Wajah diurutkan dari kiri ke kanan. Foto tanpa wajah menghasilkan `faces` kosong, bukan galat.
- `box` dan `landmarks` memakai piksel gambar asli setelah arah fotonya dibetulkan. Urutan titik: mata kanan, mata kiri, hidung, sudut mulut kanan, sudut mulut kiri. Kanan dan kiri dilihat dari orang di foto.
- `notes` berisi `kecil` atau `menoleh` bila hasilnya mungkin kurang tepat.
- `age.max` bernilai `null` untuk rentang 70 tahun ke atas.
- Pada `mode=detect`, nilai `age`, `gender`, dan `emotion` adalah `null`.

### Mencocokkan sendiri

Kemiripan dua wajah adalah hasil kali titik dari dua `embedding`, karena panjangnya sudah dibuat 1:

```python
similarity = sum(a * b for a, b in zip(first, second))
```

## POST /api/compare

| Isian | Letak | Keterangan |
| --- | --- | --- |
| `first` | form | Foto pertama, wajib |
| `second` | form | Foto kedua, wajib |

Kalau ada beberapa wajah, yang dipakai adalah wajah terbesar di tiap foto.

```json
{
  "similarity": 0.7073,
  "verdict": "sama",
  "first": { "image": { "width": 847, "height": 900 }, "faces_found": 1, "face": {} },
  "second": { "image": { "width": 653, "height": 692 }, "faces_found": 1, "face": {} },
  "duration_ms": 142
}
```

| `verdict` | `similarity` |
| --- | --- |
| `sama` | 0,46 ke atas |
| `ragu` | 0,363 sampai di bawah 0,46 |
| `berbeda` | di bawah 0,363 |

`face` berisi letak wajah, titik wajah, skor, dan catatan seperti pada `/api/analyze`.

## Galat

```json
{ "error": { "code": "image_invalid", "message": "Berkas ini bukan foto yang bisa dibaca. Pakai JPG, PNG, WebP, atau BMP." } }
```

`message` boleh ditampilkan langsung ke pengguna. Untuk logika program, pakai `code`.

| Status | `code` | Penyebab |
| --- | --- | --- |
| 404 | `http_404` | Alamat tidak ada |
| 405 | `method_not_allowed` | Memakai GET di alamat yang membutuhkan POST |
| 411 | `length_required` | Header `Content-Length` tidak ada |
| 403 | `cross_site` | Kiriman dari halaman situs lain lewat browser. Program di server atau `curl` tidak terpengaruh |
| 413 | `file_too_large` | Foto melebihi batas ukuran |
| 422 | `image_invalid` | Berkas rusak, bukan foto, atau resolusinya terlalu besar |
| 422 | `face_not_found` | Salah satu foto di `/api/compare` tidak berisi wajah |
| 422 | `request_invalid` | Isian wajib belum ada atau nilainya salah |
| 500 | `internal` | Gangguan di server |
| 503 | `busy` | Server ramai. Coba lagi setelah jeda di header `Retry-After` |
