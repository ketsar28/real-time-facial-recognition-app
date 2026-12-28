# Model diunduh di tahap terpisah, jadi tidak diunduh ulang setiap kali kode berubah.
FROM python:3.11-slim AS models
WORKDIR /src
COPY app/__init__.py app/config.py app/models.py app/
RUN python -m app.models

FROM python:3.11-slim
WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2 HOST=0.0.0.0 PORT=8000
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=models /src/models models
COPY app app
COPY web web
# Pastikan semua model bisa dimuat. Kalau tidak, build gagal di sini dan versi lama tetap jalan.
RUN python -c "import numpy as np; from app.engine import FaceEngine; FaceEngine().analyze(np.zeros((320, 320, 3), np.uint8))"
RUN useradd --system wajah
USER wajah
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import os, urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=4)"
CMD ["python", "-m", "app"]
