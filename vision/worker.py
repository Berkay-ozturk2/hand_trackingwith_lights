"""Arka planda her zaman en yeni kareyi işleyen genel amaçlı iş parçacığı çalışanı."""

from __future__ import annotations

import threading
from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")


class LatestFrameWorker(Generic[T]):
    """process() işlevini ayrı iş parçacığında, her zaman en yeni kareyle çalıştırır.

    Görüntü döngüsü sonucu beklemez; el algılama yavaşlasa da önizleme ve yayın akar.
    merge(eski, yeni): henüz okunmamış sonucun yerine yenisi geldiğinde ikisini birleştirir.
    """

    def __init__(
        self,
        process: Callable[[Any], T],
        merge: Callable[[T, T], T] | None = None,
    ) -> None:
        self._process = process
        self._merge = merge
        self._ready = threading.Condition()
        self._frame: Any = None
        self._result: T | None = None
        self._error: Exception | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame: Any) -> None:
        """Bekleyen eski kare varsa yerine bunu koyar. Kare sonradan değiştirilmemeli."""
        with self._ready:
            self._frame = frame
            self._ready.notify()

    def poll(self) -> T | None:
        """Yeni sonuç varsa döndürür, yoksa None."""
        with self._ready:
            if self._error is not None:
                raise self._error
            result, self._result = self._result, None
            return result

    def close(self) -> None:
        with self._ready:
            self._closed = True
            self._ready.notify()
        self._thread.join()

    def _run(self):
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._closed or self._frame is not None)
                if self._closed:
                    return
                frame, self._frame = self._frame, None
            try:
                result = self._process(frame)
            except Exception as error:  # ana döngüye taşınır
                with self._ready:
                    self._error = error
                return
            with self._ready:
                if self._merge is not None and self._result is not None:
                    result = self._merge(self._result, result)
                self._result = result
