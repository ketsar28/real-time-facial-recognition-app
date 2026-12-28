"""Antrean analisis.

Analisis memakai CPU penuh. Kalau semua permintaan dijalankan sekaligus, semuanya ikut lambat.
Karena itu hanya beberapa yang berjalan bersamaan, sebagian kecil boleh menunggu, dan sisanya
langsung ditolak dengan jawaban yang jelas (503) supaya antrean tidak menumpuk.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class Busy(Exception):
    """Server penuh."""


class WorkQueue:
    def __init__(self, concurrency: int, max_waiting: int, timeout: float) -> None:
        self._slots = threading.BoundedSemaphore(concurrency)
        self._limit = concurrency + max_waiting
        self._timeout = timeout
        self._inside = 0
        self._lock = threading.Lock()

    def run(self, fn: Callable[..., T], *args: object, **kwargs: object) -> T:
        """Jalankan fn di dalam satu slot. Panggil dari thread, bukan dari event loop."""
        with self._lock:
            if self._inside >= self._limit:
                raise Busy
            self._inside += 1
        try:
            if not self._slots.acquire(timeout=self._timeout):
                raise Busy
            try:
                return fn(*args, **kwargs)
            finally:
                self._slots.release()
        finally:
            with self._lock:
                self._inside -= 1
