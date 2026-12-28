"""Jalankan aplikasi:  python -m app

Model yang belum ada diunduh dulu. Port diambil dari PORT, bawaannya 8000.
"""

from __future__ import annotations

import os
import sys

import uvicorn

from app import models


def main() -> int:
    if models.missing() and models.main() != 0:
        return 1
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT") or 8000),
        proxy_headers=True,
        server_header=False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
