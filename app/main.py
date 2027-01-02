"""Server web dan API pengenalan wajah."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware.gzip import GZipMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app import engine as eng
from app import pages
from app.capacity import Busy, WorkQueue
from app.config import settings
from app.imageio import ImageError, load_bgr
from app.models import MODELS
from app.schemas import (
    AnalyzeResponse,
    CompareResponse,
    CompareSide,
    ErrorResponse,
    InfoResponse,
    ModelInfo,
    Size,
    face_out,
)

VERSION = "2.3.2"
log = logging.getLogger("wajah")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status, headers)


def busy() -> JSONResponse:
    return error(503, "busy", "Server sedang ramai. Coba lagi sebentar lagi.", {"Retry-After": "3"})


def too_large(limit: int) -> str:
    return f"Foto terlalu besar. Batasnya {limit // 1024 // 1024} MB per foto."


class BodyLimit:
    """Tolak kiriman yang terlalu besar sebelum isinya dibaca, dan batasi jumlah byte yang ditahan bersamaan.

    Tanpa batas kedua, puluhan foto 10 MB yang datang serentak bisa menghabiskan memori server
    sebelum antrean analisis sempat menolaknya.
    """

    def __init__(self, app: ASGIApp, per_file: int) -> None:
        self.app, self.per_file = app, per_file
        self.budget = 2 * (2 * per_file + 64 * 1024)  # cukup untuk dua perbandingan foto terbesar
        self.held = 0  # hanya diubah di event loop, jadi tidak perlu kunci

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if headers.get(b"sec-fetch-site") == b"cross-site":
            # Situs lain bisa menyuruh browser pengunjungnya mengirim foto ke sini tanpa mereka sadari.
            refusal = error(403, "cross_site", "Kiriman dari situs lain tidak diterima.")
            return await refusal(scope, receive, send)
        files = 2 if scope["path"] == "/api/compare" else 1
        limit = self.per_file * files + 64 * 1024  # ruang untuk pembungkus multipart
        length = headers.get(b"content-length", b"").decode("latin-1")
        if not length.isdigit():
            refusal = error(411, "length_required", "Ukuran kiriman tidak disebutkan.")
            return await refusal(scope, receive, send)
        if int(length) > limit:
            refusal = error(413, "file_too_large", too_large(self.per_file))
            return await refusal(scope, receive, send)
        if self.held + int(length) > self.budget:
            return await busy()(scope, receive, send)
        self.held += int(length)
        try:
            return await self.app(scope, receive, send)
        finally:
            self.held -= int(length)


CSP = (
    "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
    "style-src 'self'; script-src 'self'; connect-src 'self'; font-src 'self'; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
# Tampilan dokumentasi API diambil dari jsDelivr. Halaman ini satu alamat dengan tempat wajah tersimpan
# di browser, jadi versinya dikunci dan isinya dicocokkan dengan sidik berkas (integrity). Berkas yang
# diganti orang lain di sana langsung ditolak browser.
SWAGGER = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.36.0/"
SWAGGER_JS = "sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+"
SWAGGER_CSS = "sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc"
CSP_DOCS = (
    f"default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline' {SWAGGER}; "
    f"script-src 'self' {SWAGGER}; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
DOCS = f"""<!doctype html>
<html lang="id">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>API Kenali Wajah</title>
    <link rel="icon" href="/img/ikon.svg" />
    <link rel="stylesheet" href="{SWAGGER}swagger-ui.css" integrity="{SWAGGER_CSS}" crossorigin="anonymous" />
  </head>
  <body>
    <div id="swagger-ui"></div>
    <script src="{SWAGGER}swagger-ui-bundle.js" integrity="{SWAGGER_JS}" crossorigin="anonymous"></script>
    <script src="/api-docs.js"></script>
  </body>
</html>
"""


class SecurityHeaders:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        if path.startswith("/api/"):
            cache = "no-store"
        elif path.startswith("/fonts/"):
            cache = "public, max-age=31536000, immutable"
        elif path.startswith("/img/"):
            cache = "public, max-age=2592000"
        else:
            cache = "no-cache"  # boleh disimpan, tetapi selalu ditanyakan dulu ke server
        extra = {
            "Content-Security-Policy": CSP_DOCS if path == "/api/docs" else CSP,
            "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
            "Referrer-Policy": "strict-origin-when-cross-origin",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Cross-Origin-Opener-Policy": "same-origin",
            # Browser hanya memakainya di https, jadi tidak mengganggu http://localhost.
            "Strict-Transport-Security": "max-age=31536000",
            "Cache-Control": cache,
        }

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [
                    *message.get("headers", []),
                    *((k.lower().encode(), v.encode()) for k, v in extra.items()),
                ]
            await send(message)

        await self.app(scope, receive, send_with_headers)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.engine = await run_in_threadpool(eng.FaceEngine)
    app.state.queue = WorkQueue(settings.concurrency, settings.max_waiting, settings.queue_timeout)
    # Panggilan pertama selalu paling lambat, jadi dilakukan sebelum ada pengunjung.
    await run_in_threadpool(app.state.engine.analyze, np.zeros((320, 320, 3), np.uint8))
    yield


app = FastAPI(
    title="Kenali Wajah API",
    version=VERSION,
    description="Deteksi wajah, perkiraan usia dan gender, ekspresi, dan pencocokan dua foto. "
    "Foto diproses di memori dan tidak disimpan.",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url="/api/openapi.json",
)
app.add_middleware(BodyLimit, per_file=settings.max_upload_bytes)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(SecurityHeaders)


@app.exception_handler(ApiError)
async def on_api_error(_: Request, e: ApiError) -> JSONResponse:
    return error(e.status, e.code, e.message)


@app.exception_handler(ImageError)
async def on_image_error(_: Request, e: ImageError) -> JSONResponse:
    return error(422, "image_invalid", str(e))


@app.exception_handler(Busy)
async def on_busy(_: Request, __: Busy) -> JSONResponse:
    return busy()


@app.exception_handler(RequestValidationError)
async def on_validation_error(_: Request, e: RequestValidationError) -> JSONResponse:
    fields = ", ".join(sorted({str(i["loc"][-1]) for i in e.errors()}))
    return error(422, "request_invalid", f"Isian belum benar: {fields}.")


@app.exception_handler(HTTPException)
async def on_http_error(request: Request, e: HTTPException) -> Response:
    messages = {404: "Alamat ini tidak ada.", 405: "Metode ini tidak didukung di alamat ini."}
    message = messages.get(e.status_code, str(e.detail))
    return error(e.status_code, f"http_{e.status_code}", message, e.headers)


@app.exception_handler(Exception)
async def on_unexpected(_: Request, e: Exception) -> JSONResponse:
    log.exception("Kesalahan tak terduga", exc_info=e)
    return error(500, "internal", "Ada gangguan di server. Coba lagi.")


ERRORS: dict[int | str, dict] = {
    code: {"model": ErrorResponse, "description": text}
    for code, text in {
        413: "Foto terlalu besar",
        422: "Foto atau isian tidak bisa dipakai",
        503: "Server sedang ramai",
    }.items()
}


@app.get("/api/health", tags=["Sistem"], summary="Cek server")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": VERSION}


@app.get("/api/info", tags=["Sistem"], summary="Batas dan model yang dipakai")
async def info() -> InfoResponse:
    return InfoResponse(
        version=VERSION,
        max_upload_mb=settings.max_upload_mb,
        max_faces=settings.max_faces,
        match_threshold=eng.MATCH_THRESHOLD,
        maybe_threshold=eng.MAYBE_THRESHOLD,
        emotions=list(eng.EMOTIONS),
        models=[ModelInfo(file=m.file, task=m.task, license=m.license) for m in MODELS.values()],
    )


async def read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    await file.close()  # salinannya di /tmp ikut memakan memori, jadi langsung dibuang
    if len(data) > settings.max_upload_bytes:
        raise ApiError(413, "file_too_large", too_large(settings.max_upload_bytes))
    return data


def _size(image: np.ndarray) -> Size:
    return Size(width=image.shape[1], height=image.shape[0])


@app.post("/api/analyze", tags=["Wajah"], summary="Analisis semua wajah di satu foto", responses=ERRORS)
async def analyze(
    request: Request,
    file: Annotated[UploadFile, File(description="JPG, PNG, WebP, atau BMP")],
    mode: Annotated[
        Literal["full", "detect"], Query(description="detect hanya mencari letak wajah, jauh lebih cepat")
    ] = "full",
    embedding: Annotated[bool, Query(description="Sertakan 128 angka untuk pencocokan")] = False,
) -> AnalyzeResponse:
    data = await read_upload(file)
    engine: eng.FaceEngine = request.app.state.engine

    def work() -> AnalyzeResponse:
        started = time.perf_counter()
        image = load_bgr(data)
        faces = engine.analyze(image, attributes=mode == "full", embedding=embedding)
        return AnalyzeResponse(
            image=_size(image),
            faces=[face_out(f) for f in faces],
            duration_ms=round((time.perf_counter() - started) * 1000),
        )

    return await run_in_threadpool(request.app.state.queue.run, work)


@app.post("/api/compare", tags=["Wajah"], summary="Bandingkan wajah di dua foto", responses=ERRORS)
async def compare(
    request: Request,
    first: Annotated[UploadFile, File(description="Foto pertama")],
    second: Annotated[UploadFile, File(description="Foto kedua")],
) -> CompareResponse:
    uploads = [await read_upload(first), await read_upload(second)]
    engine: eng.FaceEngine = request.app.state.engine

    def work() -> CompareResponse:
        started = time.perf_counter()
        sides, vectors = [], []
        for name, data in zip(("pertama", "kedua"), uploads, strict=True):
            image = load_bgr(data)
            faces = engine.detect(image)
            if not faces:
                message = f"Tidak ada wajah di foto {name}. Pakai foto yang wajahnya terlihat jelas."
                raise ApiError(422, "face_not_found", message)
            face = max(faces, key=lambda f: f.box[2] * f.box[3])
            engine.read_embedding(image, face)
            vectors.append(face.embedding)
            size = _size(image)
            del image  # foto pertama tidak ikut menunggu di memori saat foto kedua dibuka
            out = face_out(face)
            out.embedding = None
            sides.append(CompareSide(image=size, faces_found=len(faces), face=out))
        score = eng.similarity(*vectors)
        return CompareResponse(
            similarity=round(score, 4),
            verdict=eng.verdict(score),
            first=sides[0],
            second=sides[1],
            duration_ms=round((time.perf_counter() - started) * 1000),
        )

    return await run_in_threadpool(request.app.state.queue.run, work)


@app.get("/api/analyze", include_in_schema=False)
@app.get("/api/compare", include_in_schema=False)
async def post_only() -> None:
    raise ApiError(405, "method_not_allowed", "Kirim fotonya dengan metode POST. Contohnya ada di /api/docs.")


@app.api_route("/api/docs", methods=["GET", "HEAD"], include_in_schema=False)
async def api_docs() -> HTMLResponse:
    return HTMLResponse(DOCS)


@app.get("/api/{rest:path}", include_in_schema=False)
async def unknown_api(rest: str) -> None:
    raise HTTPException(404)  # tanpa ini, alamat API yang salah dijawab dengan halaman HTML


def add_page(path: str, html: str) -> None:
    @app.api_route(path, methods=["GET", "HEAD"], include_in_schema=False)
    async def page() -> HTMLResponse:
        return HTMLResponse(pages.with_year(html))


for page_path, page_html in pages.render_all(settings.web_dir, settings.site_url).items():
    add_page(page_path, page_html)


@app.api_route("/robots.txt", methods=["GET", "HEAD"], include_in_schema=False)
async def robots() -> PlainTextResponse:
    return PlainTextResponse(pages.robots(settings.site_url))


@app.api_route("/sitemap.xml", methods=["GET", "HEAD"], include_in_schema=False)
async def sitemap() -> Response:
    return Response(pages.sitemap(settings.site_url), media_type="application/xml")


app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
