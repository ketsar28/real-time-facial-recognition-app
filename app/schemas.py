"""Bentuk jawaban API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app import engine


class ErrorBody(BaseModel):
    code: str = Field(examples=["image_invalid"])
    message: str = Field(examples=["Berkas ini bukan foto yang bisa dibaca."])


class ErrorResponse(BaseModel):
    error: ErrorBody


class Size(BaseModel):
    width: int
    height: int


class Box(BaseModel):
    x: float
    y: float
    width: float
    height: float


class Age(BaseModel):
    label: str = Field(examples=["30-39"])
    min: int
    max: int | None = Field(description="Kosong untuk rentang 70 tahun ke atas")
    confidence: float


class Gender(BaseModel):
    label: Literal["pria", "wanita"]
    confidence: float


class Emotion(BaseModel):
    label: str = Field(examples=["senang"])
    confidence: float
    scores: dict[str, float]


class FaceOut(BaseModel):
    box: Box = Field(description="Dalam piksel gambar asli, setelah arah foto dibetulkan")
    landmarks: list[tuple[float, float]] = Field(
        description="Mata kanan, mata kiri, hidung, sudut mulut kanan, sudut mulut kiri"
    )
    score: float = Field(description="Keyakinan bahwa ini wajah, 0 sampai 1")
    notes: list[Literal["kecil", "menoleh"]] = Field(description="Alasan hasil mungkin kurang tepat")
    age: Age | None = None
    gender: Gender | None = None
    emotion: Emotion | None = None
    embedding: list[float] | None = Field(None, description="128 angka, hanya bila diminta")


class AnalyzeResponse(BaseModel):
    image: Size
    faces: list[FaceOut]
    duration_ms: int


class CompareSide(BaseModel):
    image: Size
    faces_found: int
    face: FaceOut = Field(description="Wajah terbesar di foto ini")


class CompareResponse(BaseModel):
    similarity: float = Field(description="Kemiripan kosinus, -1 sampai 1")
    verdict: Literal["sama", "ragu", "berbeda"]
    first: CompareSide
    second: CompareSide
    duration_ms: int


class ModelInfo(BaseModel):
    file: str
    task: str
    license: str


class InfoResponse(BaseModel):
    version: str
    max_upload_mb: int
    max_faces: int
    match_threshold: float
    maybe_threshold: float
    emotions: list[str]
    models: list[ModelInfo]


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def age_label(index: int) -> str:
    low, high = engine.AGE_RANGES[index]
    return f"{low}+" if high is None else f"{low}-{high}"


def face_out(face: engine.Face) -> FaceOut:
    out = FaceOut(
        box=Box(**dict(zip(("x", "y", "width", "height"), (_round(v, 1) for v in face.box), strict=True))),
        landmarks=[(_round(x, 1), _round(y, 1)) for x, y in face.landmarks],
        score=_round(face.score),
        notes=face.notes,
    )
    if face.age is not None:
        i = int(face.age.argmax())
        low, high = engine.AGE_RANGES[i]
        out.age = Age(label=age_label(i), min=low, max=high, confidence=_round(face.age[i]))
    if face.gender is not None:
        i = int(face.gender.argmax())
        out.gender = Gender(label=engine.GENDERS[i], confidence=_round(face.gender[i]))
    if face.emotion is not None:
        i = int(face.emotion.argmax())
        scores = {name: _round(v) for name, v in zip(engine.EMOTIONS, face.emotion, strict=True)}
        out.emotion = Emotion(label=engine.EMOTIONS[i], confidence=_round(face.emotion[i]), scores=scores)
    if face.embedding is not None:
        out.embedding = [_round(v, 5) for v in face.embedding]
    return out
