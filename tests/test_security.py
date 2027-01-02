"""Batas dan pagar keamanan server. Penjelasannya ada di docs/keamanan.md."""

import asyncio
import re

import pytest

from app.main import BodyLimit


def send(limiter: BodyLimit, length: int, path: str = "/api/analyze") -> int:
    """Kirim satu permintaan langsung ke pembatas, lalu kembalikan kode jawabannya."""
    status = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def reply(message):
        if message["type"] == "http.response.start":
            status.append(message["status"])

    headers = [(b"content-length", str(length).encode())]
    scope = {"type": "http", "method": "POST", "path": path, "headers": headers}
    asyncio.run(limiter(scope, receive, reply))
    return status[0]


async def accepts(scope, receive, reply):
    await reply({"type": "http.response.start", "status": 200, "headers": []})


def test_kiriman_serentak_yang_terlalu_banyak_ditolak():
    limiter = BodyLimit(accepts, per_file=1_000_000)
    assert send(limiter, 1_000_000) == 200
    limiter.held = limiter.budget - 999_999  # keadaan saat banyak kiriman lain belum selesai
    assert send(limiter, 1_000_000) == 503
    assert send(limiter, 100_000) == 200  # bingkai kamera yang kecil masih muat


def test_jatah_kembali_walaupun_permintaan_gagal():
    async def breaks(scope, receive, reply):
        raise RuntimeError

    limiter = BodyLimit(breaks, per_file=1_000_000)
    with pytest.raises(RuntimeError):
        send(limiter, 500_000)
    assert limiter.held == 0


def test_dua_perbandingan_terbesar_masih_muat():
    limiter = BodyLimit(accepts, per_file=1_000_000)
    largest = 2 * 1_000_000 + 64 * 1024
    limiter.held = largest
    assert send(limiter, largest, "/api/compare") == 200


def test_skrip_dari_luar_dikunci_dengan_sidik_berkas(client):
    response = client.get("/api/docs")
    outside = re.findall(r"<(?:script|link)[^>]+https://[^>]+>", response.text)
    assert len(outside) == 2
    for tag in outside:
        assert re.search(r'integrity="sha384-[\w+/]{64}"', tag)
        assert re.search(r"@\d+\.\d+\.\d+/", tag), "versinya harus lengkap"
    assert "<script>" not in response.text
    script = re.search(r"script-src ([^;]+)", response.headers["content-security-policy"])[1]
    assert "unsafe" not in script


@pytest.mark.parametrize("path", ["/", "/foto", "/api/health", "/api/docs", "/js/main.js", "/tidak-ada"])
def test_header_ada_di_semua_jawaban(client, path):
    headers = client.get(path).headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert headers["cross-origin-opener-policy"] == "same-origin"
    assert headers["strict-transport-security"].startswith("max-age=")
    policy = headers["content-security-policy"]
    assert "object-src 'none'" in policy and "base-uri 'none'" in policy


@pytest.mark.parametrize(
    "path", ["/.env", "/.git/config", "/app/main.py", "/..%2fapp%2fmain.py", "/%2e%2e/app/main.py"]
)
def test_berkas_di_luar_folder_web_tidak_terbuka(client, path):
    assert client.get(path).status_code == 404


@pytest.mark.parametrize(("site", "status"), [("cross-site", 403), ("same-origin", 422), (None, 422)])
def test_kiriman_yang_disuruh_situs_lain_ditolak(client, site, status):
    headers = {"Sec-Fetch-Site": site} if site else {}
    response = client.post(
        "/api/analyze", files={"file": ("foto.jpg", b"<svg onload=alert(1)>")}, headers=headers
    )
    assert response.status_code == status


NAUGHTY = ["../../etc/passwd", "<script>alert(1)</script>.jpg", "a\r\nX-Jahat: 1", "foto\u202egpj.exe"]


@pytest.mark.parametrize("name", NAUGHTY)
def test_nama_berkas_aneh_tidak_berpengaruh(client, photo, name):
    response = client.post("/api/analyze?mode=detect", files={"file": (name, photo("a"), "text/html")})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert "x-jahat" not in response.headers and "script" not in response.text


def test_nama_berkas_yang_luar_biasa_panjang_ditolak(client, photo):
    response = client.post("/api/analyze", files={"file": ("x" * 5000, photo("a"), "image/jpeg")})
    assert response.status_code == 400


@pytest.mark.parametrize("path", ["/<script>alert(1)</script>", "/foto?x=<script>alert(1)</script>"])
def test_skrip_di_alamat_tidak_ditulis_ke_halaman(client, path):
    assert "alert(1)" not in client.get(path).text


def test_situs_lain_tidak_diberi_izin_membaca_jawaban(client):
    headers = client.get("/api/info", headers={"Origin": "https://contoh.example"}).headers
    assert "access-control-allow-origin" not in headers
