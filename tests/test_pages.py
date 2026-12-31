"""Alamat, keterangan, dan berkas untuk mesin pencari."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

import pytest

from app import pages
from app.config import ROOT, settings
from app.pages import PAGES, render, render_all


@pytest.mark.parametrize("path", PAGES)
def test_setiap_halaman_punya_keterangan_sendiri(client, path):
    page = PAGES[path]
    reply = client.get(path)
    assert reply.status_code == 200
    html = reply.text
    assert f"<title>{page.title}</title>" in html
    assert f'<link rel="canonical" href="{settings.site_url}{path}" />' in html
    assert f'id="view-{page.view}">' in html  # sudah tampil tanpa menunggu JavaScript
    assert (
        html.count('<section class="view') == 5
        and len(re.findall(r'<section class="view[^>]*hidden>', html)) == 4
    )
    assert 'content=""' not in html and "SITUS" not in html and "TAHUN" not in html
    assert ('content="noindex"' in html) is (not page.listed)
    assert client.head(path).status_code == 200


def test_judul_dan_keterangan_tidak_ada_yang_kembar():
    assert (
        len({p.title for p in PAGES.values()}) == len({p.description for p in PAGES.values()}) == len(PAGES)
    )
    assert all(len(p.title) <= 65 and 60 <= len(p.description) <= 200 for p in PAGES.values())


def test_data_terstruktur_bisa_dibaca():
    html = render_all(ROOT / "web", "https://contoh.id")["/"]
    data = json.loads(re.search(r'<script type="application/ld\+json">(.+?)</script>', html, re.S)[1])
    assert data["url"] == "https://contoh.id/"
    assert data["author"]["name"] == "Ketsar Ali"


@pytest.mark.parametrize(
    ("moment", "year"),
    [
        (datetime(2027, 12, 31, 16, 59, tzinfo=UTC), 2027),
        (datetime(2027, 12, 31, 17, 0, tzinfo=UTC), 2028),  # tengah malam di Indonesia
        (datetime(2035, 6, 1, tzinfo=UTC), 2035),
    ],
)
def test_tahun_hak_cipta_berganti_tanpa_menyalakan_ulang_server(client, monkeypatch, moment, year):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment.astimezone(tz)

    monkeypatch.setattr(pages, "datetime", Clock)
    for path in PAGES:
        assert f'© <span id="tahun">{year}</span>' in client.get(path).text


def test_bagian_yang_hilang_dari_html_tidak_didiamkan():
    with pytest.raises(ValueError, match="index.html"):
        render("<title>a</title>", "/", "https://contoh.id")


def test_peta_situs_dan_robots(client):
    found = set(re.findall(r"<loc>(.+?)</loc>", client.get("/sitemap.xml").text))
    assert found == {settings.site_url + path for path, page in PAGES.items() if page.listed}
    assert f"Sitemap: {settings.site_url}/sitemap.xml" in client.get("/robots.txt").text


def test_berkas_aplikasi_di_hp_lengkap(client):
    manifest = client.get("/manifest.json").json()
    for icon in manifest["icons"]:
        assert client.get(icon["src"]).headers["content-type"] == "image/png"


def test_alamat_yang_salah_menampilkan_halaman_bantuan(client):
    reply = client.get("/tidak-ada")
    assert reply.status_code == 404
    assert "Halaman ini tidak ada" in reply.text
