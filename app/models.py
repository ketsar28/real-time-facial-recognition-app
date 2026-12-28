"""Daftar model dan pengunduhnya.

Unduh sekali sebelum menjalankan aplikasi:  python -m app.models

Setiap berkas dicocokkan dengan SHA-256, jadi berkas yang rusak, terpotong, atau diganti
orang lain di sumbernya langsung ditolak.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from app.config import settings

ZOO = "https://github.com/opencv/opencv_zoo/raw/48b10fa505aeb51fbd127fc60a5c660040e823b7/models"
ONNX_ZOO = "https://github.com/onnx/models/raw/c5cae0f1942c8d7727372c7b1f6b485aa39e4421"


@dataclass(frozen=True)
class Model:
    key: str
    file: str
    task: str
    license: str
    url: str
    sha256: str

    @property
    def path(self) -> Path:
        return settings.model_dir / self.file


MODELS: dict[str, Model] = {
    m.key: m
    for m in (
        Model(
            "yunet",
            "face_detection_yunet_2023mar.onnx",
            "Mencari letak wajah dan lima titik wajah",
            "MIT",
            f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        ),
        Model(
            "sface",
            "face_recognition_sface_2021dec.onnx",
            "Mengubah wajah menjadi 128 angka untuk dicocokkan",
            "Apache-2.0",
            f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        ),
        Model(
            "fairface",
            "fairface.onnx",
            "Memperkirakan rentang usia dan gender",
            "CC BY 4.0",
            "https://github.com/yakhyo/fairface-onnx/releases/download/weights/fairface.onnx",
            "9c8c47d437cd310538d233f2465f9ed0524cb7fb51882a37f74e8bc22437fdbf",
        ),
        Model(
            "ferplus",
            "emotion-ferplus-8.onnx",
            "Membaca delapan ekspresi wajah",
            "MIT",
            f"{ONNX_ZOO}/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
            "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c",
        ),
    )
}


class ModelError(RuntimeError):
    """Model tidak ada, rusak, atau gagal diunduh."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid(model: Model) -> bool:
    return model.path.is_file() and sha256(model.path) == model.sha256


def missing() -> list[Model]:
    return [m for m in MODELS.values() if not m.path.is_file()]


def _fetch(url: str, target: Path) -> None:
    if not url.startswith("https://"):
        raise ModelError(f"Alamat model harus https: {url}")
    with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as f:  # noqa: S310
        shutil.copyfileobj(response, f, 1 << 20)


def download(model: Model, attempts: int = 3, wait: float = 2.0) -> Path:
    """Unduh satu model. Berkas baru dipakai hanya setelah checksum-nya cocok."""
    if is_valid(model):
        return model.path
    model.path.parent.mkdir(parents=True, exist_ok=True)
    partial = model.path.with_suffix(".part")
    problem = ""
    for attempt in range(1, attempts + 1):
        try:
            _fetch(model.url, partial)
            if sha256(partial) == model.sha256:
                partial.replace(model.path)
                return model.path
            problem = "checksum tidak cocok"
        except OSError as e:
            problem = str(e)
        if attempt < attempts:
            time.sleep(wait * attempt)
    partial.unlink(missing_ok=True)
    raise ModelError(f"Gagal mengunduh {model.file}: {problem}.")


def main() -> int:
    for model in MODELS.values():
        print(f"{model.file}: ", end="", flush=True)
        try:
            existed = is_valid(model)
            download(model)
        except ModelError as e:
            print("gagal")
            print(e, file=sys.stderr)
            return 1
        print("sudah ada" if existed else "selesai diunduh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
