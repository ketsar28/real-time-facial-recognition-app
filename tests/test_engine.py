import numpy as np
import pytest

from app import engine as eng
from app.config import Settings
from app.imageio import load_bgr
from tests.conftest import IMG

FRONTAL = [(30.0, 40.0), (70.0, 40.0), (50.0, 60.0), (35.0, 80.0), (65.0, 80.0)]


def test_softmax_berjumlah_satu_dan_tahan_angka_besar():
    p = eng.softmax(np.array([[1000.0, 1001.0, 0.0]]))
    assert p.sum() == pytest.approx(1)
    assert p.argmax() == 1


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [([1, 0], [2, 0], 1), ([1, 0], [0, 3], 0), ([1, 0], [-1, 0], -1), ([0, 0], [1, 0], 0)],
)
def test_kemiripan(a, b, expected):
    assert eng.similarity(np.array(a), np.array(b)) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (1, "sama"),
        (eng.MATCH_THRESHOLD, "sama"),
        (0.45, "ragu"),
        (eng.MAYBE_THRESHOLD, "ragu"),
        (0.36, "berbeda"),
    ],
)
def test_keputusan_di_batas(score, expected):
    assert eng.verdict(score) == expected


def test_catatan_kualitas():
    assert eng.quality_notes(100, FRONTAL) == []
    assert eng.quality_notes(39, FRONTAL) == ["kecil"]
    turned = [*FRONTAL[:2], (68.0, 60.0), *FRONTAL[3:]]
    assert eng.quality_notes(100, turned) == ["menoleh"]


def test_catatan_menoleh_tidak_terpengaruh_kepala_miring():
    angle = np.radians(35)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    assert eng.quality_notes(100, [tuple(turn @ np.array(p)) for p in FRONTAL]) == []


def test_titik_menumpuk_tidak_membuat_gagal():
    image = np.zeros((50, 50, 3), np.uint8)
    points = [(10.0, 10.0)] * 5
    assert eng.quality_notes(100, points) == ["menoleh"]
    assert eng.align(image, points, 224).shape == (224, 224, 3)


def test_jumlah_label_sama_dengan_keluaran_model(engine):
    outputs = engine._fairface.get_outputs()
    assert [o.shape[-1] for o in outputs[1:]] == [len(eng.GENDERS), len(eng.AGE_RANGES)]
    assert engine._ferplus.get_outputs()[0].shape[-1] == len(eng.EMOTIONS)


def test_semua_wajah_di_foto_kelompok_ditemukan(engine, photo):
    faces = engine.detect(load_bgr(photo("kelompok")))
    assert len(faces) == 7
    assert [f.box[0] for f in faces] == sorted(f.box[0] for f in faces)


def test_gambar_kosong_tidak_punya_wajah(engine):
    assert engine.analyze(np.zeros((200, 300, 3), np.uint8)) == []


@pytest.mark.parametrize("shape", [(1, 1, 3), (3, 900, 3), (2000, 10, 3)])
def test_ukuran_gambar_yang_tidak_biasa(engine, shape):
    assert engine.analyze(np.zeros(shape, np.uint8)) == []


def test_kotak_kembali_ke_ukuran_asli_dan_tidak_keluar_gambar(engine, photo):
    image = load_bgr(photo("a"))
    big = image.repeat(2, axis=0).repeat(2, axis=1)
    small_face, big_face = engine.detect(image)[0], engine.detect(big)[0]
    assert big_face.box == pytest.approx([v * 2 for v in small_face.box], rel=0.06)
    cut = image[:, int(small_face.box[0] + small_face.box[2] * 0.25) :]
    for face in engine.detect(np.ascontiguousarray(cut)):
        assert face.box[0] >= 0
        assert face.box[0] + face.box[2] <= cut.shape[1]


def test_batas_jumlah_wajah_mengutamakan_yang_terbesar(engine, photo, monkeypatch):
    image = load_bgr(photo("kelompok"))
    sizes = sorted((f.box[2] * f.box[3] for f in engine.detect(image)), reverse=True)
    monkeypatch.setattr(engine, "config", Settings(max_faces=2))
    kept = sorted((f.box[2] * f.box[3] for f in engine.detect(image)), reverse=True)
    assert kept == pytest.approx(sizes[:2])


def test_atribut_foto_contoh(engine, photo):
    face = engine.analyze(load_bgr(photo("a")), embedding=True)[0]
    assert eng.GENDERS[face.gender.argmax()] == "wanita"
    assert eng.EMOTIONS[face.emotion.argmax()] == "senang"
    for values in (face.gender, face.age, face.emotion):
        assert values.sum() == pytest.approx(1)
    assert face.embedding.shape == (128,)
    assert np.linalg.norm(face.embedding) == pytest.approx(1)


def test_orang_yang_sama_dikenali_dan_orang_lain_tidak(engine, photo):
    a, b, c = (engine.analyze(load_bgr(photo(n)), False, True)[0].embedding for n in "abc")
    assert eng.verdict(eng.similarity(a, b)) == "sama"
    assert eng.verdict(eng.similarity(a, c)) != "sama"
    assert eng.verdict(eng.similarity(b, c)) != "sama"


def test_galeri_contoh_terbaca_semua(engine):
    crowds = {"swafoto-sepuluh": 10, "awak-stasiun": 7, "empat-astronaut": 4, "swafoto-berdua": 2}
    files = [f for f in (IMG / "contoh").glob("*.webp") if not f.stem.endswith("-kecil")]
    found = {f.stem: len(engine.detect(load_bgr(f.read_bytes()))) for f in files}
    assert found == {name: crowds.get(name, 1) for name in found}
    assert crowds.keys() <= found.keys()


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("charles-bolden-1986", "charles-bolden"),
        ("koichi-wakata-1992", "koichi-wakata"),
        ("scott-kelly", "scott-kelly-2019"),
        ("stephanie-wilson", "stephanie-wilson-2020"),
    ],
)
def test_contoh_orang_yang_sama_tetap_dikenali_setelah_belasan_tahun(engine, first, second):
    images = [load_bgr((IMG / "contoh" / f"{name}.webp").read_bytes()) for name in (first, second)]
    a, b = (engine.analyze(image, False, True)[0].embedding for image in images)
    assert eng.verdict(eng.similarity(a, b)) == "sama"


def test_kepala_miring_tetap_terbaca(engine, photo):
    import cv2

    image = load_bgr(photo("a"))
    h, w = image.shape[:2]
    face = engine.detect(image)[0]
    center = (face.box[0] + face.box[2] / 2, face.box[1] + face.box[3] / 2)
    tilted = cv2.warpAffine(image, cv2.getRotationMatrix2D(center, 25, 1), (w, h))
    straight, rotated = (engine.analyze(i, embedding=True)[0] for i in (image, tilted))
    assert eng.similarity(straight.embedding, rotated.embedding) > 0.7
    assert rotated.emotion.argmax() == straight.emotion.argmax()
