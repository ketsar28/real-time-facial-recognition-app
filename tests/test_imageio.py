import numpy as np
import pytest
from PIL import Image

from app import imageio
from app.imageio import ImageError, load_bgr


def test_warna_dibaca_sebagai_bgr(encode):
    image = load_bgr(encode(Image.new("RGB", (4, 3), (255, 0, 0))))
    assert image.shape == (3, 4, 3)
    assert image[0, 0].tolist() == [0, 0, 255]


def test_arah_foto_mengikuti_exif(encode):
    exif = Image.Exif()
    exif[0x0112] = 6  # diputar 90 derajat, seperti foto tegak dari HP
    image = load_bgr(encode(Image.new("RGB", (40, 20)), "JPEG", exif=exif))
    assert image.shape[:2] == (40, 20)


@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_bagian_transparan_menjadi_putih(encode, mode):
    image = load_bgr(encode(Image.new(mode, (2, 2), 0)))
    assert (image == 255).all()


@pytest.mark.parametrize("mode", ["L", "P", "1", "CMYK"])
def test_mode_warna_lain_tetap_tiga_kanal(encode, mode):
    data = encode(Image.new(mode, (5, 5)), "JPEG" if mode == "CMYK" else "PNG")
    assert load_bgr(data).shape == (5, 5, 3)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "BMP"])
def test_format_yang_didukung(encode, fmt):
    assert load_bgr(encode(np.zeros((8, 8, 3), np.uint8), fmt)).shape == (8, 8, 3)


@pytest.mark.parametrize("data", [b"", b"bukan gambar", b"\xff\xd8\xff\xe0rusak", b"GIF89a"])
def test_berkas_rusak_ditolak(data):
    with pytest.raises(ImageError):
        load_bgr(data)


def test_gambar_terpotong_ditolak(photo):
    with pytest.raises(ImageError):
        load_bgr(photo("a")[:5000])


def test_format_di_luar_daftar_ditolak(encode):
    with pytest.raises(ImageError):
        load_bgr(encode(Image.new("RGB", (4, 4)), "GIF"))


def test_resolusi_berlebihan_ditolak(encode, monkeypatch):
    monkeypatch.setattr(imageio, "MAX_PIXELS", 99)
    with pytest.raises(ImageError, match="Resolusi"):
        load_bgr(encode(Image.new("RGB", (10, 10))))
