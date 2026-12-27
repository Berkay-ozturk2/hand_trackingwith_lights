"""Arka planda her zaman en yeni kareyi işleyen genel amaçlı iş parçacığı çalışanı."""

import threading


class LatestFrameWorker:
    """process() işlevini ayrı iş parçacığında, her zaman en yeni kareyle çalıştırır.

    Görüntü döngüsü sonucu beklemez; el algılama yavaşlasa da önizleme ve yayın akar.
    merge(eski, yeni): henüz okunmamış sonucun yerine yenisi geldiğinde ikisini birleştirir.
    """

    def __init__(self, process, merge=None):
        self._process = process
        self._merge = merge
        self._ready = threading.Condition()
        self._frame = None
        self._result = None
        self._error = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame):
        """Bekleyen eski kare varsa yerine bunu koyar. Kare sonradan değiştirilmemeli."""
        with self._ready:
            self._frame = frame
            self._ready.notify()

    def poll(self):
        """Yeni sonuç varsa döndürür, yoksa None."""
        with self._ready:
            if self._error is not None:
                raise self._error
            result, self._result = self._result, None
            return result

    def close(self):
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
