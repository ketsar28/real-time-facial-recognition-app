"""Membaca gambar unggahan dengan aman."""

from __future__ import annotations

import io
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PIXELS = 40_000_000
FORMATS = ("JPEG", "PNG", "WEBP", "BMP")


class ImageError(ValueError):
    """Gambar tidak bisa dipakai. Pesannya aman ditampilkan ke pengguna."""


def load_bgr(data: bytes) -> np.ndarray:
    """Ubah isi berkas menjadi gambar BGR yang arahnya sudah mengikuti EXIF."""
    if not data:
        raise ImageError("Berkasnya kosong. Pilih foto lain.")
    try:
        with warnings.catch_warnings():
            # Ukuran sudah diperiksa sendiri sebelum gambar dibuka penuh.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data), formats=FORMATS)
        width, height = image.size
        if width * height > MAX_PIXELS:
            raise ImageError(f"Resolusi foto terlalu besar. Batasnya {MAX_PIXELS // 1_000_000} megapiksel.")
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            # Bagian transparan dibuat putih. Kalau langsung dibuang, warnanya bisa jadi acak.
            rgba = image.convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, "white")
            image = Image.alpha_composite(canvas, rgba)
        rgb = np.asarray(image.convert("RGB"))
    except ImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError) as e:
        raise ImageError("Berkas ini bukan foto yang bisa dibaca. Pakai JPG, PNG, WebP, atau BMP.") from e
    return np.ascontiguousarray(rgb[:, :, ::-1])
