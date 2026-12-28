import numpy as np
import pytest

from app.capacity import Busy
from app.config import settings
from app.main import app


def analyze(client, data, **params):
    return client.post("/api/analyze", files={"file": ("foto.jpg", data, "image/jpeg")}, params=params)


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_info_menyebut_batas_dan_lisensi(client):
    body = client.get("/api/info").json()
    assert body["max_upload_mb"] == settings.max_upload_mb
    assert len(body["emotions"]) == 8
    assert {m["license"] for m in body["models"]} >= {"MIT", "Apache-2.0"}


def test_analisis_lengkap(client, photo):
    response = analyze(client, photo("kelompok"))
    assert response.status_code == 200
    body = response.json()
    assert body["image"] == {"width": 1600, "height": 1203}
    assert len(body["faces"]) == 7
    for face in body["faces"]:
        assert 0.7 <= face["score"] <= 1
        assert len(face["landmarks"]) == 5
        assert 0 <= face["box"]["x"] <= 1600 - face["box"]["width"] + 0.1
        assert face["gender"]["label"] in {"pria", "wanita"}
        assert face["emotion"]["confidence"] == max(face["emotion"]["scores"].values())
        assert sum(face["emotion"]["scores"].values()) == pytest.approx(1, abs=0.01)
        assert face["embedding"] is None


def test_perkiraan_ras_tidak_pernah_dikirim(client, photo):
    text = analyze(client, photo("a")).text.lower()
    assert "race" not in text
    assert "ras" not in text.replace("rasio", "")


def test_mode_deteksi_tidak_membaca_atribut(client, photo):
    face = analyze(client, photo("a"), mode="detect").json()["faces"][0]
    assert face["age"] is face["gender"] is face["emotion"] is None


def test_sidik_wajah_hanya_bila_diminta(client, photo):
    face = analyze(client, photo("a"), mode="detect", embedding=True).json()["faces"][0]
    assert len(face["embedding"]) == 128
    assert np.linalg.norm(face["embedding"]) == pytest.approx(1, abs=0.001)


def test_foto_tanpa_wajah_bukan_galat(client, encode):
    body = analyze(client, encode(np.full((90, 120, 3), 128, np.uint8))).json()
    assert body["faces"] == []
    assert body["image"] == {"width": 120, "height": 90}


@pytest.mark.parametrize("data", [b"", b"bukan gambar", b"%PDF-1.7"])
def test_berkas_bukan_foto(client, data):
    response = analyze(client, data)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "image_invalid"


def test_isian_salah_dijelaskan(client, photo):
    missing = client.post("/api/analyze")
    wrong = analyze(client, photo("a"), mode="cepat")
    for response, field in ((missing, "file"), (wrong, "mode")):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "request_invalid"
        assert field in response.json()["error"]["message"]


def test_foto_terlalu_besar(client):
    response = analyze(client, b"0" * (settings.max_upload_bytes + 100_000))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


def test_foto_sedikit_di_atas_batas_juga_ditolak(client):
    assert analyze(client, b"0" * (settings.max_upload_bytes + 1)).status_code == 413


def test_kiriman_tanpa_ukuran_ditolak(client):
    response = client.post("/api/analyze", content=iter([b"abc"]))
    assert response.status_code == 411


def test_bandingkan_orang_yang_sama(client, photo):
    body = client.post("/api/compare", files={"first": photo("a"), "second": photo("b")}).json()
    assert body["verdict"] == "sama"
    assert body["similarity"] > 0.46
    assert body["first"]["faces_found"] == 1
    assert body["first"]["face"]["embedding"] is None


def test_bandingkan_orang_berbeda(client, photo):
    body = client.post("/api/compare", files={"first": photo("a"), "second": photo("c")}).json()
    assert body["verdict"] != "sama"


def test_bandingkan_menyebut_foto_yang_tidak_ada_wajahnya(client, photo, encode):
    blank = encode(np.zeros((60, 60, 3), np.uint8))
    response = client.post("/api/compare", files={"first": photo("a"), "second": blank})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "face_not_found"
    assert "kedua" in response.json()["error"]["message"]


def test_server_ramai(client, photo, monkeypatch):
    def full(*_, **__):
        raise Busy

    monkeypatch.setattr(app.state.queue, "run", full)
    response = analyze(client, photo("a"))
    assert response.status_code == 503
    assert response.headers["retry-after"] == "3"


def test_galat_tak_terduga_tidak_membocorkan_rincian(client, photo, monkeypatch):
    def broken(*_, **__):
        raise RuntimeError("rahasia: /srv/app")

    monkeypatch.setattr(app.state.engine, "analyze", broken)
    response = analyze(client, photo("a"))
    assert response.status_code == 500
    assert "rahasia" not in response.text


def test_alamat_dan_metode_yang_salah(client):
    assert client.get("/api/tidak-ada").json()["error"]["code"] == "http_404"
    assert client.get("/api/analyze").status_code == 405


def test_header_keamanan(client):
    headers = client.get("/api/health").headers
    assert headers["x-content-type-options"] == "nosniff"
    assert "camera=(self)" in headers["permissions-policy"]
    assert "frame-ancestors 'none'" in headers["content-security-policy"]
    assert headers["cache-control"] == "no-store"


def test_dokumentasi_api_tersedia(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    assert {"/api/analyze", "/api/compare", "/api/info", "/api/health"} <= set(paths)
    assert client.get("/api/docs").status_code == 200
