"""Mesin analisis wajah: deteksi, usia, gender, ekspresi, dan sidik wajah.

Tidak ada gambar atau hasil yang disimpan. Semuanya hanya ada di memori selama satu permintaan.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from app import models
from app.config import Settings, settings

AGE_RANGES: tuple[tuple[int, int | None], ...] = (
    (0, 2),
    (3, 9),
    (10, 19),
    (20, 29),
    (30, 39),
    (40, 49),
    (50, 59),
    (60, 69),
    (70, None),
)
GENDERS = ("pria", "wanita")
EMOTIONS = ("netral", "senang", "kaget", "sedih", "marah", "jijik", "takut", "meremehkan")

# Kemiripan kosinus. Pada belasan foto awak NASA, orang yang sama umumnya bernilai 0,48 sampai
# 0,81, tetapi ada pasangan orang berbeda yang mencapai 0,44. Batas bawaan SFace (0,363) karena
# itu hanya dipakai sebagai awal zona "ragu", dan "sama" baru dinyatakan mulai 0,46.
MATCH_THRESHOLD = 0.46
MAYBE_THRESHOLD = 0.363

SMALL_FACE = 40  # piksel di gambar asli
TURNED_RATIO = 0.32

# Letak lima titik wajah pada potongan 112 x 112 yang dipakai saat model dilatih.
_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class Face:
    row: np.ndarray  # 15 angka dari YuNet: kotak, lima titik, skor
    box: tuple[float, float, float, float]
    landmarks: list[tuple[float, float]]
    score: float
    notes: list[str] = field(default_factory=list)
    gender: np.ndarray | None = None
    age: np.ndarray | None = None
    emotion: np.ndarray | None = None
    embedding: np.ndarray | None = None


def softmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).ravel()
    exp = np.exp(values - values.max())
    return exp / exp.sum()


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Kemiripan kosinus dua sidik wajah, dari -1 sampai 1."""
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / norm) if norm else 0.0


def verdict(score: float) -> str:
    if score >= MATCH_THRESHOLD:
        return "sama"
    return "ragu" if score >= MAYBE_THRESHOLD else "berbeda"


def quality_notes(size: float, landmarks: list[tuple[float, float]]) -> list[str]:
    """Hal yang membuat hasil kurang bisa dipercaya: wajah kecil atau menoleh."""
    notes = []
    if size < SMALL_FACE:
        notes.append("kecil")
    right, left, nose = (np.array(p) for p in landmarks[:3])
    axis = left - right
    span = float(np.linalg.norm(axis))
    if span:
        offset = abs(float(np.dot(nose - (right + left) / 2, axis / span))) / span
    if not span or offset > TURNED_RATIO:
        notes.append("menoleh")
    return notes


def align(image: np.ndarray, landmarks: list[tuple[float, float]], size: int) -> np.ndarray:
    """Putar dan potong wajah supaya mata, hidung, dan mulut selalu di tempat yang sama."""
    source = np.array(landmarks, dtype=np.float32)
    matrix, _ = cv2.estimateAffinePartial2D(source, _TEMPLATE * (size / 112), method=cv2.LMEDS)
    if matrix is None:
        center = source.mean(axis=0)
        return cv2.getRectSubPix(image, (size, size), (float(center[0]), float(center[1])))
    return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR)


def upright_square(image: np.ndarray, face: Face, size: int, scale: float) -> np.ndarray:
    """Potong persegi di sekitar kotak wajah dengan mata mendatar."""
    x, y, w, h = face.box
    right, left = face.landmarks[0], face.landmarks[1]
    angle = float(np.degrees(np.arctan2(left[1] - right[1], left[0] - right[0])))
    cx, cy = x + w / 2, y + h / 2
    zoom = size / (max(w, h) * scale)
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, zoom)
    matrix[:, 2] += (size / 2 - cx, size / 2 - cy)
    flags = cv2.INTER_LINEAR if zoom > 1 else cv2.INTER_AREA
    return cv2.warpAffine(image, matrix, (size, size), flags=flags)


class FaceEngine:
    def __init__(self, config: Settings = settings) -> None:
        absent = models.missing()
        if absent:
            names = ", ".join(m.file for m in absent)
            raise models.ModelError(f"Model belum ada: {names}. Jalankan: python -m app.models")
        self.config = config
        path = {key: str(m.path) for key, m in models.MODELS.items()}
        # Objek OpenCV menyimpan keadaan di dalamnya, jadi tidak boleh dipakai dua thread sekaligus.
        self._detector_lock = threading.Lock()
        self._recognizer_lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create(path["yunet"], "", (320, 320), 0.7, 0.3, 500)
        self._recognizer = cv2.FaceRecognizerSF.create(path["sface"], "")
        self._fairface = self._session(path["fairface"])
        self._ferplus = self._session(path["ferplus"])

    def _session(self, path: str | Path) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.config.model_threads
        options.log_severity_level = 3
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def detect(self, image: np.ndarray) -> list[Face]:
        height, width = image.shape[:2]
        scale = min(1.0, self.config.detect_side / max(height, width))
        small = image
        if scale < 1:
            target = (max(1, round(width * scale)), max(1, round(height * scale)))
            small = cv2.resize(image, target, interpolation=cv2.INTER_AREA)
        with self._detector_lock:
            self._detector.setInputSize((small.shape[1], small.shape[0]))
            _, rows = self._detector.detect(small)
        if rows is None:
            return []
        ratio = np.array([width / small.shape[1], height / small.shape[0]], dtype=np.float32)
        faces = []
        for row in rows:
            row = row.astype(np.float32).copy()
            row[:14] = (row[:14].reshape(7, 2) * ratio).ravel()
            x, y, w, h = (float(v) for v in row[:4])
            left, top = max(0.0, x), max(0.0, y)
            right, bottom = min(float(width), x + w), min(float(height), y + h)
            if right - left < 1 or bottom - top < 1:
                continue
            landmarks = [(float(a), float(b)) for a, b in row[4:14].reshape(5, 2)]
            faces.append(
                Face(
                    row=row,
                    box=(left, top, right - left, bottom - top),
                    landmarks=landmarks,
                    score=float(row[14]),
                    notes=quality_notes(min(w, h), landmarks),
                )
            )
        # Wajah terbesar diutamakan kalau jumlahnya melebihi batas, lalu diurutkan dari kiri.
        faces.sort(key=lambda f: f.box[2] * f.box[3], reverse=True)
        return sorted(faces[: self.config.max_faces], key=lambda f: f.box[0])

    def read_attributes(self, image: np.ndarray, face: Face) -> None:
        crop = align(image, face.landmarks, 224)[:, :, ::-1].astype(np.float32) / 255
        tensor = ((crop - _MEAN) / _STD).transpose(2, 0, 1)[None]
        # Model ini juga punya keluaran ras. Nilainya sengaja tidak dibaca dan tidak dikirim.
        _, gender, age = self._fairface.run(None, {self._fairface.get_inputs()[0].name: tensor})
        face.gender, face.age = softmax(gender), softmax(age)

        gray = cv2.cvtColor(upright_square(image, face, 64, 1.1), cv2.COLOR_BGR2GRAY)
        # FER+ dilatih dengan nilai 0 sampai 255, jadi tidak boleh dibagi 255.
        tensor = gray.astype(np.float32)[None, None]
        face.emotion = softmax(self._ferplus.run(None, {self._ferplus.get_inputs()[0].name: tensor})[0])

    def read_embedding(self, image: np.ndarray, face: Face) -> None:
        with self._recognizer_lock:
            crop = self._recognizer.alignCrop(image, face.row)
            vector = self._recognizer.feature(crop).ravel().astype(np.float64)
        norm = np.linalg.norm(vector)
        face.embedding = vector / norm if norm else vector

    def analyze(self, image: np.ndarray, attributes: bool = True, embedding: bool = False) -> list[Face]:
        faces = self.detect(image)
        for face in faces:
            if attributes:
                self.read_attributes(image, face)
            if embedding:
                self.read_embedding(image, face)
        return faces
