"""Membaca gambar unggahan dengan aman."""

from __future__ import annotations

import io
import threading
import warnings
from contextlib import nullcontext

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Foto sekecil 150 KB bisa berisi puluhan megapiksel. Yang menentukan pemakaian memori adalah jumlah
# pikselnya, bukan ukuran berkasnya, jadi keduanya dibatasi.
MAX_PIXELS = 25_000_000
MAX_PIXELS_WEBP = 12_500_000  # pembaca WebP memakai memori dua kali lebih banyak per piksel
MAX_SIDE = 16_000
LARGE = 4_000_000  # di atas ini, foto dibuka satu per satu
STRIP = 512
_one_large = threading.Lock()
FORMATS = ("JPEG", "PNG", "WEBP", "BMP")


class ImageError(ValueError):
    """Gambar tidak bisa dipakai. Pesannya aman ditampilkan ke pengguna."""


def _to_bgr(image: Image.Image) -> np.ndarray:
    """Ubah warnanya sepotong demi sepotong, supaya salinan foto penuh tidak menumpuk di memori."""
    see_through = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    out = np.empty((image.height, image.width, 3), np.uint8)
    for top in range(0, image.height, STRIP):
        part = image.crop((0, top, image.width, min(top + STRIP, image.height)))
        if see_through:
            # Bagian transparan dibuat putih. Kalau langsung dibuang, warnanya bisa jadi acak.
            part = part.convert("RGBA")
            part = Image.alpha_composite(Image.new("RGBA", part.size, "white"), part)
        out[top : top + STRIP] = np.asarray(part.convert("RGB"))[:, :, ::-1]
    return out


def load_bgr(data: bytes) -> np.ndarray:
    """Ubah isi berkas menjadi gambar BGR yang arahnya sudah mengikuti EXIF."""
    if not data:
        raise ImageError("Berkasnya kosong. Pilih foto lain.")
    try:
        with warnings.catch_warnings():
            # Ukuran sudah diperiksa sendiri sebelum gambar dibuka penuh.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data), formats=FORMATS)
        pixels = image.width * image.height
        limit = MAX_PIXELS_WEBP if image.format == "WEBP" else MAX_PIXELS
        if pixels > limit or max(image.size) > MAX_SIDE:
            raise ImageError(
                f"Resolusi foto terlalu besar. Batasnya {limit // 1_000_000} megapiksel, "
                f"dan sisi terpanjangnya {MAX_SIDE} piksel."
            )
        with _one_large if pixels > LARGE else nullcontext():
            ImageOps.exif_transpose(image, in_place=True)
            return _to_bgr(image)
    except ImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError) as e:
        raise ImageError("Berkas ini bukan foto yang bisa dibaca. Pakai JPG, PNG, WebP, atau BMP.") from e
