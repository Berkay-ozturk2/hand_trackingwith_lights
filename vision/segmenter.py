"""Soyut arka uç tabanlı (legacy/tasks) senkron ve asenkron kişi maskesi üreticileri."""

from __future__ import annotations

import cv2
import numpy as np

import config
from vision.backends import SegmenterBackend, create_segmenter_backend
from vision.worker import LatestFrameWorker


class PersonSegmenter:
    """1/4 çözünürlükte yumuşatılmış kişi maskesi üretir (float32, 0..1)."""

    def __init__(
        self,
        interval: int | None = None,
        backend: str | SegmenterBackend | None = None,
        model_path: str | None = None,
    ) -> None:
        self._interval = config.SEGMENTATION_INTERVAL if interval is None else interval
        if isinstance(backend, SegmenterBackend):
            self._backend: SegmenterBackend = backend
        else:
            self._backend = create_segmenter_backend(backend, model_path=model_path)
        self._previous: np.ndarray | None = None
        self._frames = 0

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        # Maske, ışık motorunun beklediği gibi karenin 1/MASK_SCALE boyutundadır.
        size = (frame_bgr.shape[1] // config.MASK_SCALE, frame_bgr.shape[0] // config.MASK_SCALE)
        if self._previous is not None and self._previous.shape != size[::-1]:
            self._previous = None
        self._frames += 1
        if self._previous is not None and (self._frames - 1) % self._interval:
            return self._previous
        small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        raw = self._backend.segment(rgb)
        if getattr(self._backend, "is_matte", False):
            # RVM gibi sürekli alpha-matte üreten arka uçlar kendi zamansal belleğine ve ince saç
            # detayına sahiptir: eşik sıkıştırma ve Gauss bulanıklaştırma ayrıntıyı bozmasın.
            mask = np.clip(raw, 0.0, 1.0).astype(np.float32)
            self._previous = mask
            return mask

        # Kararsız olasılıkları sıkıştır, smoothstep ile yumuşak kenar bırak.
        mask = np.clip((raw - config.MASK_LOW) / (config.MASK_HIGH - config.MASK_LOW), 0.0, 1.0)
        mask = mask * mask * (3.0 - 2.0 * mask)
        mask = mask.astype(np.float32)
        if config.MASK_ERODE:
            mask = cv2.erode(mask, None, iterations=config.MASK_ERODE)
        mask = cv2.GaussianBlur(mask, (config.MASK_BLUR, config.MASK_BLUR), 0)

        if self._previous is not None:
            mask = cv2.addWeighted(
                mask, config.MASK_EMA, self._previous, 1.0 - config.MASK_EMA, 0.0
            )
        self._previous = mask
        return mask

    def close(self) -> None:
        self._backend.close()


class AsyncPersonSegmenter:
    """Segmentasyonu ayrı iş parçacığında, 1/MASK_SCALE (320x180) girişle çalıştırır.

    process() beklemez: kareyi iş parçacığına bırakır ve elindeki en son maskeyi döndürür
    (ilk sonuç gelene kadar None; ışık motoru bunu "kişi bilinmiyor" sayar).
    """

    def __init__(self, backend: str | SegmenterBackend | None = None, model_path: str | None = None) -> None:
        self._inner = PersonSegmenter(
            interval=config.SEGMENTATION_ASYNC_INTERVAL,
            backend=backend,
            model_path=model_path,
        )
        self._worker = LatestFrameWorker(self._inner.process)
        self.mask: np.ndarray | None = None

    def process(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        self._worker.submit(frame_bgr)
        fresh = self._worker.poll()
        if fresh is not None:
            self.mask = fresh
        return self.mask

    def close(self) -> None:
        self._worker.close()
        self._inner.close()
