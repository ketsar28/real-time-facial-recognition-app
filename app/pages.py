"""Alamat, judul, dan keterangan tiap halaman, supaya masing-masing bisa ditemukan mesin pencari."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import NamedTuple

WIB = timezone(timedelta(hours=7))


class Page(NamedTuple):
    view: str
    title: str
    description: str
    listed: bool = True  # dicantumkan di peta situs


# Judulnya sama dengan TITLES di web/js/main.js.
PAGES = {
    "/": Page(
        "kamera",
        "Kenali Wajah: deteksi wajah, usia, dan ekspresi dari kamera",
        "Deteksi wajah langsung dari kamera browser: perkiraan usia, gender, ekspresi, dan nama orang yang "
        "sudah disimpan. Gratis, tanpa daftar, dan foto tidak disimpan di server.",
    ),
    "/foto": Page(
        "foto",
        "Baca wajah dari foto: usia, gender, dan ekspresi | Kenali Wajah",
        "Unggah foto untuk menemukan semua wajah beserta perkiraan usia, gender, dan ekspresinya. Wajah juga "
        "bisa disamarkan sebelum fotonya dibagikan. Hasil bisa diunduh sebagai gambar atau CSV.",
    ),
    "/bandingkan": Page(
        "bandingkan",
        "Bandingkan dua wajah: apakah orang yang sama? | Kenali Wajah",
        "Cocokkan wajah di dua foto dan lihat seberapa mirip keduanya, walaupun fotonya berjarak belasan "
        "tahun. Gratis, langsung di browser, dan foto tidak disimpan.",
    ),
    "/tersimpan": Page(
        "tersimpan",
        "Wajah tersimpan | Kenali Wajah",
        "Daftar orang yang dikenali di kamera dan foto. Datanya hanya ada di browser Anda.",
        listed=False,
    ),
    "/tentang": Page(
        "tentang",
        "Cara kerja, batas, dan privasi | Kenali Wajah",
        "Bagaimana wajah ditemukan dan dicocokkan, sejauh mana hasilnya bisa dipercaya, dan apa yang terjadi "
        "pada foto Anda.",
    ),
}


def _swap(html: str, pattern: str, value: str) -> str:
    """Ganti isi satu bagian. Galat bila bagiannya tidak ada, supaya tidak hilang diam-diam."""
    result, count = re.subn(pattern, lambda m: m[1] + escape(value) + m[2], html, count=1)
    if not count:
        raise ValueError(f"web/index.html tidak punya bagian {pattern}")
    return result


def render(template: str, path: str, site: str) -> str:
    """HTML satu halaman: keterangannya sesuai, dan isinya sudah tampil tanpa menunggu JavaScript."""
    page = PAGES[path]
    html = template
    for pattern, value in (
        (r"(<title>).*?(</title>)", page.title),
        (r'(<meta name="description" content=").*?(")', page.description),
        (r'(<meta property="og:title" content=").*?(")', page.title),
        (r'(<meta property="og:description" content=").*?(")', page.description),
        (r'(<meta property="og:url" content=").*?(")', site + path),
        (r'(<link rel="canonical" href=").*?(")', site + path),
        (r'(<body data-view=").*?(")', page.view),
    ):
        html = _swap(html, pattern, value)
    if page.view != "kamera":  # foto pembuka beranda tidak ikut dimuat di halaman lain
        html = html.replace(' fetchpriority="high"', ' loading="lazy"', 1)
    if not page.listed:
        html = html.replace("</title>", '</title>\n    <meta name="robots" content="noindex" />', 1)
    html = html.replace("SITUS/", f"{escape(site)}/")
    html = html.replace(f' id="view-{page.view}" hidden', f' id="view-{page.view}"', 1)
    return html.replace(f'<a href="{path}">', f'<a href="{path}" aria-current="page">', 1)


def render_all(web_dir: Path, site: str) -> dict[str, str]:
    template = (web_dir / "index.html").read_text(encoding="utf-8")
    return {path: render(template, path, site) for path in PAGES}


def with_year(html: str) -> str:
    """Isi tahun hak cipta saat halaman dibuka, karena server bisa menyala melewati pergantian tahun."""
    return html.replace("TAHUN", str(datetime.now(WIB).year), 1)


def sitemap(site: str) -> str:
    urls = "".join(
        f"<url><loc>{escape(site + path)}</loc></url>" for path, page in PAGES.items() if page.listed
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>'
    )


def robots(site: str) -> str:
    return f"User-agent: *\nDisallow: /api/\nAllow: /\n\nSitemap: {site}/sitemap.xml\n"
