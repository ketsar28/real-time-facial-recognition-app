import hashlib
from dataclasses import replace

import pytest

from app import models
from app.config import Settings, _int


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "settings", Settings(model_dir=tmp_path))
    return replace(
        models.MODELS["yunet"],
        file="uji.onnx",
        url="https://contoh.test/uji",
        sha256=hashlib.sha256(b"isi").hexdigest(),
    )


def test_daftar_model_lengkap():
    for model in models.MODELS.values():
        assert model.url.startswith("https://")
        assert len(model.sha256) == 64
        assert model.license


def test_unduhan_yang_cocok_disimpan(sample, monkeypatch):
    monkeypatch.setattr(models, "_fetch", lambda url, target: target.write_bytes(b"isi"))
    assert models.download(sample).read_bytes() == b"isi"
    assert not sample.path.with_suffix(".part").exists()


def test_model_yang_sudah_ada_tidak_diunduh_lagi(sample, monkeypatch):
    sample.path.write_bytes(b"isi")
    monkeypatch.setattr(models, "_fetch", lambda *_: pytest.fail("tidak perlu mengunduh"))
    models.download(sample)


def test_checksum_salah_ditolak_dan_tidak_meninggalkan_berkas(sample, monkeypatch):
    monkeypatch.setattr(models, "_fetch", lambda url, target: target.write_bytes(b"palsu"))
    with pytest.raises(models.ModelError, match="checksum"):
        models.download(sample, attempts=2, wait=0)
    assert list(sample.path.parent.iterdir()) == []


def test_koneksi_putus_dicoba_lagi(sample, monkeypatch):
    calls = []

    def flaky(url, target):
        calls.append(url)
        if len(calls) < 3:
            raise OSError("putus")
        target.write_bytes(b"isi")

    monkeypatch.setattr(models, "_fetch", flaky)
    models.download(sample, wait=0)
    assert len(calls) == 3


def test_alamat_tanpa_https_ditolak(sample, tmp_path):
    with pytest.raises(models.ModelError, match="https"):
        models._fetch("http://contoh.test/uji", tmp_path / "x")


def test_pengaturan_angka(monkeypatch):
    monkeypatch.setenv("UJI", "7")
    assert _int("UJI", 1) == 7
    monkeypatch.setenv("UJI", "0")
    assert _int("UJI", 5) == 1
    monkeypatch.setenv("UJI", "")
    assert _int("UJI", 5) == 5
    monkeypatch.setenv("UJI", "banyak")
    with pytest.raises(ValueError, match="UJI"):
        _int("UJI", 5)
