import threading

import pytest

from app.capacity import Busy, WorkQueue


def test_hasil_dan_galat_diteruskan_lalu_slot_kosong_lagi():
    queue = WorkQueue(1, 0, 0.1)
    assert queue.run(lambda a, b: a + b, 1, b=2) == 3
    with pytest.raises(ZeroDivisionError):
        queue.run(lambda: 1 / 0)
    assert queue.run(lambda: "ok") == "ok"


def _hold(queue):
    started, release = threading.Event(), threading.Event()

    def work():
        started.set()
        release.wait(5)

    thread = threading.Thread(target=queue.run, args=(work,))
    thread.start()
    assert started.wait(5)
    return thread, release


@pytest.mark.parametrize(("waiting", "timeout"), [(0, 5), (1, 0.05)])
def test_penuh_langsung_ditolak_dan_antrean_punya_batas_tunggu(waiting, timeout):
    queue = WorkQueue(1, waiting, timeout)
    thread, release = _hold(queue)
    try:
        with pytest.raises(Busy):
            queue.run(lambda: None)
    finally:
        release.set()
        thread.join()
    assert queue.run(lambda: 1) == 1
