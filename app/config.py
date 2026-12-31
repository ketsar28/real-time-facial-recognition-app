"""Pengaturan aplikasi. Semua nilai bisa diganti lewat environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return max(minimum, int(raw)) if raw else default
    except ValueError as e:
        raise ValueError(f"{name} harus berupa angka bulat, bukan {raw!r}.") from e


@dataclass(frozen=True)
class Settings:
    model_dir: Path = field(default_factory=lambda: Path(os.environ.get("MODEL_DIR") or ROOT / "models"))
    web_dir: Path = ROOT / "web"
    # Alamat situs yang ditulis di peta situs, tautan utama, dan pratinjau tautan.
    site_url: str = field(
        default_factory=lambda: (os.environ.get("SITE_URL") or "https://visage.ketsarali.my.id").rstrip("/")
    )
    max_upload_mb: int = field(default_factory=lambda: _int("MAX_UPLOAD_MB", 10))
    max_faces: int = field(default_factory=lambda: _int("MAX_FACES", 30))
    # Sisi terpanjang gambar saat mencari wajah. Atribut tetap dibaca dari gambar asli.
    detect_side: int = field(default_factory=lambda: _int("DETECT_SIDE", 1024, 160))
    # Jumlah analisis yang berjalan bersamaan, dan jumlah yang boleh mengantre.
    concurrency: int = field(default_factory=lambda: _int("WORK_CONCURRENCY", 2))
    max_waiting: int = field(default_factory=lambda: _int("WORK_MAX_WAITING", 16, 0))
    queue_timeout: int = field(default_factory=lambda: _int("WORK_QUEUE_TIMEOUT", 10))
    model_threads: int = field(default_factory=lambda: _int("MODEL_THREADS", 2))

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
