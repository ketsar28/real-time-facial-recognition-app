from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import models
from app.main import app

IMG = Path(__file__).resolve().parent.parent / "web" / "img"


def pytest_sessionstart() -> None:
    absent = models.missing()
    if absent:
        pytest.exit("Model belum ada. Jalankan dulu: python -m app.models", returncode=2)


@pytest.fixture(scope="session")
def client():
    # Lifespan memuat model sekali untuk semua test.
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(scope="session")
def engine(client):
    return app.state.engine


@pytest.fixture(scope="session")
def photo():
    def read(name: str) -> bytes:
        return (IMG / f"contoh-{name}.jpg").read_bytes()

    return read


@pytest.fixture(scope="session")
def encode():
    def run(image: Image.Image | np.ndarray, fmt: str = "PNG", **options: object) -> bytes:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        out = io.BytesIO()
        image.save(out, fmt, **options)
        return out.getvalue()

    return run
