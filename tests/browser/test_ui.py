"""Test antarmuka di Chrome sungguhan, dengan kamera tiruan."""

from __future__ import annotations

import csv
import math
import socket
import threading
import time

import cv2
import httpx
import pytest
import uvicorn
from PIL import Image

from app.main import app
from tests.conftest import IMG

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect
pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 60
    while not server.started:
        assert time.monotonic() < deadline, "server tidak menyala"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/"
    server.should_exit = True
    thread.join(10)


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    # Video kamera tiruan: foto kelompok yang bergeser perlahan.
    video = tmp_path_factory.mktemp("kamera") / "kamera.mjpeg"
    photo = cv2.imread(str(IMG / "contoh-kelompok.jpg"))
    with video.open("wb") as f:
        for i in range(120):
            x = int(160 + 60 * math.sin(i / 120 * 2 * math.pi))
            f.write(cv2.imencode(".jpg", photo[120:840, x : x + 1280])[1].tobytes())
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch(
            channel="chrome",
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-video-capture={video}",
            ],
        )
        yield b
        b.close()


@pytest.fixture
def page(browser, url):
    context = browser.new_context(
        viewport={"width": 1280, "height": 800}, permissions=["camera"], base_url=url
    )
    page = context.new_page()
    problems: list[str] = []
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.on(
        "console",
        lambda m: problems.append(f"{m.text} {m.location.get('url', '')}") if m.type == "error" else None,
    )
    page.problems = problems
    page.goto("/")
    yield page
    context.close()
    assert problems == []


def test_kamera_melacak_dan_mengenali_orang(page):
    page.click("#cam-start")
    expect(page.locator("#cam-faces .mood").first).to_be_visible(timeout=15_000)
    page.wait_for_timeout(2500)
    shown = page.locator("#cam-faces .face").count()
    assert 5 <= shown <= 7
    page.locator("#cam-faces .btn").first.click()
    page.fill("dialog input", "Sari")
    page.keyboard.press("Enter")
    expect(page.locator("#cam-faces h3", has_text="Sari")).to_be_visible(timeout=10_000)
    expect(page.locator("#cam-ticks .on").first).to_be_attached()

    page.click("#cam-shot")
    expect(page.locator("#photo-faces h3", has_text="Sari")).to_be_visible(timeout=15_000)
    page.click('.tabs a[href="/"]')
    expect(page.locator("#cam-start")).to_be_visible()
    assert page.evaluate("document.querySelector('#cam-video').srcObject") is None


PAINTED = """(selector) => {
  const canvas = document.querySelector(selector);
  const { data } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
  return data.some((value, i) => i % 4 === 3 && value > 0);
}"""


def wait_painted(page, selector, wanted=True):
    """Tunggu sampai kanvas berisi gambar, atau kosong bila `wanted` False."""
    deadline = time.monotonic() + 15
    while page.evaluate(PAINTED, selector) is not wanted:
        assert time.monotonic() < deadline, f"{selector} tidak sesuai harapan"
        page.wait_for_timeout(100)


def test_beranda_bergerak_dari_wajah_ke_wajah(page):
    wait_painted(page, "#hero-overlay")
    shift = "new DOMMatrix(document.querySelector('#cam-idle').style.transform).e"
    assert page.evaluate(shift) > -10
    page.mouse.move(1150, 260)  # wajah paling kanan, jadi fotonya bergeser ke kiri
    deadline = time.monotonic() + 5
    while page.evaluate(shift) > -60:
        assert time.monotonic() < deadline, "foto tidak bergeser ke wajah yang ditunjuk"
        page.wait_for_timeout(100)


def test_adegan_gulir_menjelaskan_langkah_satu_per_satu(page):
    shown = page.locator(".story-step.on h3")
    go = """(part) => {
        const story = document.querySelector("#cam-story");
        scrollTo(0, story.offsetTop + (story.offsetHeight - innerHeight) * part);
    }"""
    for part, title in ((0.1, "dicari"), (0.5, "Usia"), (0.95, "Dikenali"), (0.3, "diluruskan")):
        page.evaluate(go, part)
        expect(shown).to_have_count(1)
        expect(shown).to_contain_text(title)
    wait_painted(page, "#story-canvas")
    page.locator("#cam-start-end").click()
    expect(page.locator("#cam-stage")).to_be_visible()
    expect(page.locator("#cam-story")).to_be_hidden()
    page.click("#cam-stop")
    expect(page.locator("#cam-start")).to_be_visible()


def test_tanpa_gerakan_semua_isi_langsung_terbaca(page):
    page.emulate_media(reduced_motion="reduce")
    page.reload()
    for step in page.locator(".story-step").all():
        expect(step).to_have_css("opacity", "1")
    page.evaluate("location.hash = 'tentang'")
    expect(page.locator("#view-tentang")).to_be_visible()
    assert page.evaluate("document.getAnimations().length") == 0


def test_izin_kamera_ditolak_dijelaskan(page):
    page.evaluate(
        """() => {
            const refuse = () => Promise.reject(new DOMException("", "NotAllowedError"));
            navigator.mediaDevices.getUserMedia = refuse;
        }"""
    )
    page.click("#cam-start")
    expect(page.locator("#cam-problem")).to_contain_text("Izin kamera ditolak")
    expect(page.locator("#cam-start")).to_be_enabled()


def test_foto_lihat_ganti_hapus_dan_unduh(page):
    page.goto("/#foto")
    page.click("#photo-sample")
    expect(page.locator("#photo-faces .face")).to_have_count(7, timeout=15_000)

    with page.expect_download() as info:
        page.click("#photo-csv")
    with open(info.value.path(), encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7
    assert rows[0]["foto"] == "contoh-kelompok.jpg"
    with page.expect_download() as info:
        page.click("#photo-save")
    assert Image.open(info.value.path()).size == (1600, 1203)

    page.click("#photo-stage")
    dialog = page.locator("dialog")
    expect(dialog).to_be_visible()
    with page.expect_file_chooser() as chooser:
        dialog.get_by_role("button", name="Ganti").click()
    chooser.value.set_files(IMG / "contoh-a.jpg")
    expect(page.locator("#photo-faces .face")).to_have_count(1, timeout=15_000)
    expect(page.locator("#photo-strip img")).to_have_count(1)

    page.click("#photo-remove")
    expect(page.locator("#photo-empty")).to_be_visible()


SEND = """async ([kind, name]) => {
  const blob = await (await fetch(`/img/${name}.jpg`)).blob();
  const data = new DataTransfer();
  data.items.add(new File([blob], `${name}.jpg`, { type: "image/jpeg" }));
  const init = { bubbles: true, cancelable: true };
  document.body.dispatchEvent(kind === "drop"
    ? new DragEvent("drop", { ...init, dataTransfer: data })
    : new ClipboardEvent("paste", { ...init, clipboardData: data }));
}"""


@pytest.mark.parametrize("kind", ["drop", "paste"])
def test_foto_bisa_diseret_dan_ditempel_dari_halaman_mana_pun(page, kind):
    page.evaluate(SEND, [kind, "contoh-a"])
    expect(page.locator("#photo-faces .face")).to_have_count(1, timeout=15_000)
    assert page.url.endswith("/foto")


def test_berkas_rusak_dan_foto_tanpa_wajah(page):
    page.goto("/#foto")
    with page.expect_file_chooser() as chooser:
        page.click("#photo-pick")
    chooser.value.set_files({"name": "rusak.jpg", "mimeType": "image/jpeg", "buffer": b"bukan foto"})
    expect(page.locator("#toast")).to_contain_text("bukan foto")
    with page.expect_file_chooser() as chooser:
        page.click("#photo-pick")
    blank = cv2.imencode(
        ".png", cv2.cvtColor(cv2.imread(str(IMG / "contoh-a.jpg"))[:40, :40], cv2.COLOR_BGR2GRAY)
    )
    chooser.value.set_files({"name": "kosong.png", "mimeType": "image/png", "buffer": blank[1].tobytes()})
    expect(page.locator("#photo-count")).to_have_text("Tidak ada wajah yang ditemukan", timeout=15_000)


def test_bandingkan_dua_foto(page):
    page.goto("/#bandingkan")
    page.locator("#cmp-samples .pair").first.click()
    expect(page.locator("#cmp-result h2")).to_have_text("Kemungkinan besar orang yang sama", timeout=15_000)
    wait_painted(page, "#cmp-links")
    expect(page.locator(".scale b")).to_have_text("0,71")
    page.locator("#slot-1").get_by_role("button", name="Hapus").click()
    expect(page.locator("#cmp-result h2")).to_have_count(0)
    wait_painted(page, "#cmp-links", wanted=False)
    page.evaluate(SEND, ["paste", "contoh-c"])
    expect(page.locator("#cmp-result h2")).not_to_have_text(
        "Kemungkinan besar orang yang sama", timeout=15_000
    )


def test_galeri_contoh_di_halaman_foto(page):
    page.goto("/foto")
    gallery = page.locator("#photo-gallery button")
    expect(gallery).to_have_count(20)
    gallery.filter(has_text="Jessica Meir").click()
    expect(page.locator("#photo-faces .face")).to_have_count(1, timeout=15_000)
    assert page.evaluate("scrollY") == 0

    page.locator("#photo-strip").get_by_role("button", name="Foto contoh").click()
    page.locator("dialog").get_by_role("button", name="Empat astronaut").click()
    expect(page.locator("dialog[open]")).to_have_count(0)
    expect(page.locator("#photo-faces .face")).to_have_count(4, timeout=15_000)

    page.goto("/foto")
    page.click("#photo-random")
    expect(page.locator("#photo-strip img")).to_have_count(4, timeout=15_000)
    expect(page.locator("#photo-count")).to_have_text("1 wajah ditemukan", timeout=15_000)


def test_bandingkan_dengan_wajah_contoh_pilihan_dan_acak(page):
    page.goto("/bandingkan")
    for slot, name in enumerate(("Mae Jemison", "Frank Rubio")):
        page.locator(f"#slot-{slot}").get_by_role("button", name="Pakai contoh").click()
        page.locator("dialog").get_by_role("button", name=name).click()
    result = page.locator("#cmp-result h2")
    expect(result).to_have_text("Kemungkinan besar orang yang berbeda", timeout=15_000)

    before = page.locator("#slot-1 .stage img").get_attribute("src")
    page.click("#cmp-random")
    expect(page.locator("#slot-1 .stage img")).not_to_have_attribute("src", before, timeout=15_000)
    expect(result).to_be_visible(timeout=15_000)


def test_wajah_tersimpan_bertahan_diganti_nama_dan_dihapus(page):
    page.goto("/#tersimpan")
    with page.expect_file_chooser() as chooser:
        page.click("#people-add")
    chooser.value.set_files(IMG / "contoh-a.jpg")
    page.fill("dialog input", "<b>Sari</b>")
    page.keyboard.press("Enter")
    expect(page.locator(".person h2")).to_have_text("<b>Sari</b>")

    page.reload()
    page.get_by_role("button", name="Ganti nama").click()
    page.fill("dialog input", "Sari")
    page.keyboard.press("Enter")
    expect(page.locator(".person h2")).to_have_text("Sari")

    page.evaluate("location.hash = 'foto'")
    with page.expect_file_chooser() as chooser:
        page.click("#photo-pick")
    chooser.value.set_files([IMG / "contoh-b.jpg", IMG / "contoh-c.jpg"])
    expect(page.locator("#photo-strip img")).to_have_count(2)
    page.locator("#photo-strip button").first.click()
    expect(page.locator("#photo-faces h3")).to_have_text("Sari", timeout=15_000)
    page.locator("#photo-strip button").nth(1).click()
    expect(page.locator("#photo-faces h3")).to_have_text("Wajah 1", timeout=15_000)

    page.evaluate("location.hash = 'tersimpan'")
    page.locator(".person").get_by_role("button", name="Hapus").click()
    page.locator("dialog").get_by_role("button", name="Hapus").click()
    expect(page.locator("#people-empty")).to_be_visible()


def add_person(page, photo, name):
    page.evaluate("location.hash = 'tersimpan'")
    with page.expect_file_chooser() as chooser:
        page.click("#people-add")
    chooser.value.set_files(IMG / photo)
    page.fill("dialog input", name)
    page.keyboard.press("Enter")
    expect(page.locator(".person h2").filter(has_text=name)).to_be_visible()


def test_cadangan_dipulihkan_setelah_data_dihapus(page):
    add_person(page, "contoh-a.jpg", "Sari")
    with page.expect_download() as info:
        page.click("#people-backup")
    assert info.value.suggested_filename.startswith("cadangan-wajah-")
    backup = info.value.path().read_bytes()

    page.click("#people-clear")
    page.locator("dialog").get_by_role("button", name="Hapus semua").click()
    expect(page.locator("#people-empty")).to_be_visible()

    def restore(content):
        with page.expect_file_chooser() as chooser:
            page.click("#people-restore")
        chooser.value.set_files({"name": "c.json", "mimeType": "application/json", "buffer": content})

    restore(b"rusak")
    expect(page.locator("#toast")).to_contain_text("bukan cadangan")
    expect(page.locator("#people-empty")).to_be_visible()
    restore(backup)
    expect(page.locator(".person h2")).to_have_text("Sari")
    restore(backup)
    expect(page.locator("#toast")).to_contain_text("sudah ada")
    expect(page.locator(".person")).to_have_count(1)

    page.evaluate("location.hash = 'foto'")
    page.evaluate(SEND, ["drop", "contoh-b"])
    expect(page.locator("#photo-faces h3")).to_have_text("Sari", timeout=15_000)
    expect(page.locator("#photo-faces .face-title")).to_contain_text("Kemiripan 0,71")


def test_wajah_yang_disamarkan_tidak_terbaca_lagi(page, url):
    add_person(page, "contoh-a.jpg", "Sari")
    page.evaluate("location.hash = 'foto'")
    page.click("#photo-sample")
    expect(page.locator("#photo-faces .face")).to_have_count(7, timeout=15_000)
    page.click("#photo-blur")
    dialog = page.locator("dialog")
    faces = dialog.locator(".pick-row button")
    expect(dialog.locator('.pick-row [aria-pressed="true"]')).to_have_count(7)

    def saved_faces():
        with page.expect_download() as info:
            dialog.get_by_role("button", name="Unduh foto").click()
        with httpx.Client(base_url=url) as client:
            reply = client.post("/api/analyze?mode=detect", files={"file": info.value.path().read_bytes()})
        assert reply.status_code == 200
        return reply.json()["faces"]

    assert saved_faces() == []
    faces.nth(2).click()
    assert len(saved_faces()) == 1
    for i in (0, 1, 3, 4, 5, 6):
        faces.nth(i).click()
    expect(dialog.get_by_role("button", name="Unduh foto")).to_be_disabled()
    dialog.get_by_role("button", name="Semua wajah").click()
    expect(dialog.locator('.pick-row [aria-pressed="true"]')).to_have_count(7)


def test_foto_disaring_menurut_orang(page):
    add_person(page, "contoh-a.jpg", "Sari")
    page.evaluate("location.hash = 'foto'")
    with page.expect_file_chooser() as chooser:
        page.click("#photo-pick")
    chooser.value.set_files([IMG / "contoh-c.jpg", IMG / "contoh-b.jpg", IMG / "contoh-a.jpg"])
    group = page.locator("#photo-people")
    group.get_by_role("button", name="Sari, 2 foto").click(timeout=20_000)
    expect(page.locator("#photo-strip img")).to_have_count(2)
    expect(page.locator("#photo-faces h3")).to_have_text("Sari")
    group.get_by_role("button", name="Semua foto").click()
    expect(page.locator("#photo-strip img")).to_have_count(3)


def test_bandingkan_memilih_wajah_di_foto_kelompok(page):
    page.goto("/#bandingkan")
    page.evaluate(SEND, ["paste", "contoh-kelompok"])
    expect(page.locator("#slot-0 img").first).to_be_visible()
    page.evaluate(SEND, ["paste", "contoh-kelompok"])
    result = page.locator("#cmp-result h2")
    expect(result).to_have_text("Kemungkinan besar orang yang sama", timeout=20_000)
    choices = page.locator("#slot-1 .pick-row button")
    expect(choices).to_have_count(7)
    page.locator('#slot-1 .pick-row [aria-pressed="false"]').first.click()
    expect(result).not_to_have_text("Kemungkinan besar orang yang sama")
    expect(page.locator('#slot-1 .pick-row [aria-pressed="true"]')).to_have_count(1)
    assert_fits(page, "pilihan wajah")


def test_ringkasan_sesi_setelah_kamera_dimatikan(page):
    expect(page.locator("#cam-recap")).to_be_hidden()
    page.click("#cam-start")
    expect(page.locator("#cam-summary")).to_contain_text("Paling sering", timeout=30_000)
    page.click("#cam-stop")
    page.click("#cam-recap")
    dialog = page.locator("dialog")
    expect(dialog).to_contain_text("wajah sekaligus")
    with page.expect_download() as info:
        dialog.get_by_role("button", name="Unduh CSV").click()
    with open(info.value.path(), encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows
    assert max(int(r["jumlah_wajah"]) for r in rows) >= 1


def test_ganti_kamera_berpindah_dan_kembali(browser, url):
    # Video dari berkas hanya terbaca sebagai satu kamera, jadi test ini memakai Chrome tersendiri.
    chrome = browser.browser_type.launch(
        channel="chrome",
        args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream=device-count=2"],
    )
    page = chrome.new_context(permissions=["camera"]).new_page()
    page.goto(url)
    page.click("#cam-start")
    page.wait_for_selector("#cam-flip:visible", timeout=20_000)
    used = "document.querySelector('#cam-video').srcObject?.getVideoTracks()[0].getSettings().deviceId"
    first = page.evaluate(used)
    for expected_same in (False, True):
        before = page.evaluate(used)
        page.click("#cam-flip")
        deadline = time.monotonic() + 15
        while page.evaluate(used) in (None, before):
            assert time.monotonic() < deadline, "kamera tidak berpindah"
            page.wait_for_timeout(100)
        assert (page.evaluate(used) == first) is expected_same
    chrome.close()


def test_setiap_halaman_punya_alamat_dan_tombol_kembali(page):
    page.click('.tabs a[href="/bandingkan"]')
    expect(page.locator("#view-bandingkan")).to_be_visible()
    assert page.url.endswith("/bandingkan")
    page.click('.tabs a[href="/tentang"]')
    expect(page).to_have_title("Cara kerja, batas, dan privasi | Kenali Wajah")
    page.go_back()
    expect(page.locator("#view-bandingkan")).to_be_visible()
    page.reload()
    expect(page.locator("#view-bandingkan")).to_be_visible()
    expect(page.locator('.tabs a[aria-current="page"]')).to_have_text("Bandingkan")
    page.goto("/#foto")  # tautan lama
    expect(page.locator("#view-foto")).to_be_visible()
    assert page.url.endswith("/foto")


def test_tampilan_tetap_terbuka_tanpa_internet(page):
    page.evaluate("navigator.serviceWorker.ready.then(() => true)")
    page.context.set_offline(True)
    page.goto("/foto")
    expect(page.get_by_role("heading", name="Baca wajah dari foto")).to_be_visible()
    expect(page.locator("#photo-random")).to_be_hidden()  # contoh tidak bisa dibaca tanpa internet
    page.context.set_offline(False)
    expect(page.locator("#photo-gallery button")).to_have_count(20)
    expect(page.locator("#photo-gallery img").first).not_to_have_js_property("naturalWidth", 0)


def test_beranda_beristirahat_saat_bingkai_diam(page):
    """Penggambaran tidak boleh berjalan terus-menerus saat tidak ada yang berubah."""
    page.wait_for_timeout(2500)
    idle = page.evaluate(
        """() => new Promise((done) => {
            const canvas = document.querySelector("#hero-overlay").getContext("2d");
            const clear = canvas.clearRect.bind(canvas);
            let frames = 0, still = 0, last = 0;
            canvas.clearRect = (...a) => (frames++, clear(...a));
            const timer = setInterval(() => { if (frames === last) still++; last = frames; }, 100);
            setTimeout(() => (clearInterval(timer), done(still)), 5000);
        })"""
    )
    assert idle >= 8


def test_nama_pemilik_ada_di_kaki_semua_halaman(page):
    for view in ("kamera", "foto", "bandingkan", "tersimpan", "tentang"):
        page.evaluate("v => (location.hash = v)", view)
        owner = page.locator(".foot-owner")
        expect(owner).to_be_visible()
        expect(owner).to_have_text(f"© {time.localtime().tm_year} Ketsar Ali. Hak cipta dilindungi.")


def test_cadangan_yang_terlalu_besar_ditolak(page):
    message = page.evaluate(
        """async () => {
            const { restore } = await import("/js/saved.js");
            await restore({ size: 200 * 1024 * 1024, text: async () => "{}" });
            return document.body.textContent.includes("terlalu besar untuk sebuah cadangan");
        }"""
    )
    assert message


def test_tahun_hak_cipta_mengikuti_jam_pengunjung(page):
    page.clock.set_fixed_time("2031-01-02T03:00:00Z")
    page.reload()
    expect(page.locator("#tahun")).to_have_text("2031")


def test_tema_diingat(page):
    before = page.evaluate("document.documentElement.dataset.theme")
    page.click("#tema")
    page.reload()
    assert page.evaluate("document.documentElement.dataset.theme") != before


def assert_fits(page, where):
    """Tidak ada yang keluar dari layar, dan semua tombol cukup besar untuk jari."""
    width = page.viewport_size["width"]
    assert page.evaluate("document.documentElement.scrollWidth") <= width, where
    small, outside = page.evaluate(
        """(width) => {
            const shown = [...document.querySelectorAll("button, .btn, .tabs a")]
                .filter((e) => e.checkVisibility({ visibilityProperty: true }) && e.offsetWidth);
            const box = (e) => e.getBoundingClientRect();
            const names = (list) => list.map((e) => e.textContent.trim());
            return [
                names(shown.filter((e) => e.offsetHeight < 40)), // tidak terpengaruh kartu yang bergerak
                names(shown.filter((e) => box(e).left < -1 || box(e).right > width + 1)),
            ];
        }""",
        width,
    )
    assert small == [], where
    assert outside == [], where


# Dua ukuran terakhir adalah HP yang dimiringkan.
SIZES = [(320, 568), (390, 844), (768, 1024), (1280, 780), (568, 320), (844, 390)]


@pytest.mark.parametrize("size", SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_semua_halaman_muat_di_layar(page, size):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    expect(page.locator("#cam-start")).to_be_in_viewport(ratio=1)
    for view in ("kamera", "foto", "bandingkan", "tersimpan", "tentang"):
        page.evaluate("v => (location.hash = v)", view)
        expect(page.locator(f"#view-{view}")).to_be_visible()
        assert_fits(page, view)


@pytest.mark.parametrize("size", [(320, 568), (568, 320)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_hasil_muat_di_layar_kecil(page, size):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.evaluate("location.hash = 'foto'")
    page.click("#photo-sample")
    expect(page.locator("#photo-faces .face")).to_have_count(7, timeout=30_000)
    assert_fits(page, "hasil foto")

    page.locator("#photo-faces .btn").first.click()
    page.fill("dialog input", "Muhammad Abdurrahman Wijayakusuma Putra")
    page.keyboard.press("Enter")
    expect(page.locator("dialog[open]")).to_have_count(0)
    page.evaluate("location.hash = 'tersimpan'")
    expect(page.locator(".person h2")).to_be_visible()
    assert_fits(page, "wajah tersimpan")

    page.evaluate("location.hash = 'bandingkan'")
    page.locator("#cmp-samples .pair").first.click()
    expect(page.locator("#cmp-result h2")).to_be_visible(timeout=30_000)
    assert_fits(page, "hasil perbandingan")

    page.evaluate("location.hash = 'kamera'")
    page.click("#cam-start")
    expect(page.locator("#cam-faces .face").first).to_be_visible(timeout=30_000)
    assert_fits(page, "kamera menyala")


def test_dokumentasi_api_tampil_dengan_aturan_skrip_yang_ketat(page):
    page.goto("/api/docs")
    expect(page.locator(".opblock-post")).to_have_count(2, timeout=20_000)


@pytest.fixture
def phone(browser, url):
    """Buka HP tiruan dengan layar sentuh. Pilihan lain diteruskan ke Playwright."""
    opened = []

    def start(path="/", size=(390, 664), **more):
        context = browser.new_context(
            viewport={"width": size[0], "height": size[1]},
            is_mobile=True,
            has_touch=True,
            base_url=url,
            **more,
        )
        page = context.new_page()
        problems: list[str] = []
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
        opened.append((context, problems))
        page.goto(path)
        return page

    yield start
    for context, problems in opened:
        context.close()
        assert problems == []


def drag(page, start, end):
    """Geser satu jari dari `start` ke `end`."""
    finger = page.context.new_cdp_session(page)

    def send(kind, points):
        finger.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": points})

    send("touchStart", [{"x": start[0], "y": start[1]}])
    for i in range(1, 9):
        x, y = (a + (b - a) * i / 8 for a, b in zip(start, end, strict=True))
        send("touchMove", [{"x": x, "y": y}])
    send("touchEnd", [])


def wait_until(page, expression, message):
    deadline = time.monotonic() + 5
    while not page.evaluate(expression):
        assert time.monotonic() < deadline, message
        page.wait_for_timeout(50)


def test_hp_beranda_digeser_ke_wajah_lain_dan_tetap_bisa_digulir(phone):
    page = phone()
    wait_painted(page, "#hero-overlay")
    shift = "new DOMMatrix(document.querySelector('#cam-idle').style.transform).e"
    drag(page, (120, 200), (320, 205))  # ke ujung kiri foto dulu
    page.wait_for_timeout(1000)
    before = page.evaluate(shift)
    for _ in range(3):
        drag(page, (320, 200), (120, 205))
    wait_until(page, f"{shift} < {before - 60}", "foto tidak berpindah ke wajah di sebelahnya")
    drag(page, (200, 400), (200, 150))
    wait_until(page, "scrollY > 100", "beranda tidak bisa digulir")


def test_hp_yang_di_tengah_layar_ikut_bergerak(phone):
    page = phone("/bandingkan")
    pairs = page.locator("#cmp-samples .pair")
    expect(pairs).to_have_count(9)
    pairs.nth(4).evaluate("(e) => e.scrollIntoView({ block: 'center' })")
    expect(pairs.nth(4)).to_have_class("pair near")
    expect(pairs.nth(8)).to_have_class("pair")
    pairs.nth(8).evaluate("(e) => e.scrollIntoView({ block: 'center' })")
    expect(pairs.nth(4)).to_have_class("pair")

    page.goto("/foto")
    expect(page.locator("#photo-pick")).to_have_class("drop drop-dark near")
    expect(page.locator("#photo-pick .by-touch")).to_be_visible()
    expect(page.locator("#photo-pick .by-mouse")).to_be_hidden()


def test_efek_tengah_layar_hanya_untuk_layar_sentuh_yang_boleh_bergerak(page, phone):
    page.goto("/foto")
    expect(page.locator("#photo-pick .by-mouse")).to_be_visible()
    calm = phone("/foto", reduced_motion="reduce")
    for shown in (page, calm):
        shown.wait_for_timeout(500)
        assert shown.locator(".near").count() == 0


@pytest.mark.parametrize("size", [(390, 664), (320, 568), (844, 390)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_hp_sorotan_wajah_mengikuti_kartu_yang_dibaca(phone, size):
    page = phone("/foto", size)
    page.tap("#photo-sample")
    cards = page.locator("#photo-faces .face")
    expect(cards).to_have_count(7, timeout=30_000)
    lit = page.locator("#photo-faces .on")
    expect(lit).to_have_count(0)
    assert_fits(page, "hasil foto")
    # HP tegak menggulir halamannya, HP miring menggulir daftarnya.
    down = """(part) => {
        const list = document.querySelector("#photo-faces");
        const inside = list.scrollHeight - list.clientHeight;
        if (getComputedStyle(list).maxHeight !== "none") list.scrollTop = inside * part;
        else scrollTo(0, scrollY + list.getBoundingClientRect().top - 330 + list.offsetHeight * part);
    }"""
    page.evaluate(down, 0.5)
    expect(lit).to_have_count(1)
    first = lit.locator("h3").inner_text()
    expect(page.locator("#photo-stage")).to_be_in_viewport(ratio=0.95)
    page.evaluate(down, 0.95)
    expect(lit.locator("h3")).not_to_have_text(first)
    expect(page.locator("#photo-stage")).to_be_in_viewport(ratio=0.95)
    page.evaluate("document.querySelector('#photo-faces').scrollTop = 0; scrollTo(0, 0)")
    expect(lit).to_have_count(0)


def test_hp_sorotan_benar_walau_langsung_digulir_atau_kartunya_diketuk(phone):
    """Digulir selagi kartunya masih naik, saat tinggi daftarnya belum tetap."""
    page = phone("/foto", (390, 844))
    page.tap("#photo-sample")
    cards = page.locator("#photo-faces .face")
    expect(cards).to_have_count(7, timeout=30_000)
    page.evaluate("scrollTo(0, 650)")
    page.wait_for_timeout(900)
    assert page.locator("#photo-faces .on").count() == 1
    page.evaluate("scrollTo(0, 0)")
    expect(page.locator("#photo-faces .on")).to_have_count(0)
    cards.nth(0).locator("h3").tap()
    expect(cards.nth(0)).to_have_class("face enter on")


def test_hp_foto_digeser_ke_foto_berikutnya(phone):
    page = phone("/foto")
    page.tap("#photo-random")
    strip = page.locator("#photo-strip button:has(img)")
    expect(strip).to_have_count(4, timeout=15_000)
    expect(page.locator("#photo-count")).to_have_text("1 wajah ditemukan", timeout=15_000)
    # Diketuk sebelum digeser, karena Chrome kadang menelan ketukan yang datang tepat setelah geseran.
    page.tap("#photo-stage")
    page.locator("dialog").get_by_role("button", name="Tutup").tap()
    expect(page.locator("dialog")).to_have_count(0)
    for start, end, at in ((300, 100, 1), (300, 100, 2), (100, 300, 1), (100, 300, 0), (100, 300, 0)):
        drag(page, (start, 200), (end, 205))
        expect(strip.nth(at)).to_have_attribute("aria-current", "true")
        page.wait_for_timeout(100)
    assert page.locator("dialog").count() == 0  # geseran tidak dianggap ketukan
