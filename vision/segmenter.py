"""MediaPipe Selfie Segmentation tabanlı senkron ve asenkron kişi maskesi üreticileri."""

import cv2
import mediapipe as mp
import numpy as np

import config
from vision.worker import LatestFrameWorker


class PersonSegmenter:
    """1/4 çözünürlükte yumuşatılmış kişi maskesi üretir (float32, 0..1)."""

    def __init__(self, interval=None):
        self._interval = config.SEGMENTATION_INTERVAL if interval is None else interval
        self._model = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=config.SEGMENTATION_MODEL
        )
        self._previous = None
        self._frames = 0

    def process(self, frame_bgr):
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
        raw = self._model.process(rgb).segmentation_mask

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

    def close(self):
        self._model.close()


class AsyncPersonSegmenter:
    """Segmentasyonu ayrı iş parçacığında, 1/MASK_SCALE (320x180) girişle çalıştırır.

    process() beklemez: kareyi iş parçacığına bırakır ve elindeki en son maskeyi döndürür
    (ilk sonuç gelene kadar None; ışık motoru bunu "kişi bilinmiyor" sayar). Maske
    ışık motorunda tam kareye cv2.resize ile pürüzsüz büyütülür.
    """

    def __init__(self):
        self._inner = PersonSegmenter(interval=config.SEGMENTATION_ASYNC_INTERVAL)
        self._worker = LatestFrameWorker(self._inner.process)
        self.mask = None

    def process(self, frame_bgr):
        self._worker.submit(frame_bgr)
        fresh = self._worker.poll()
        if fresh is not None:
            self.mask = fresh
        return self.mask

    def close(self):
        self._worker.close()
        self._inner.close()
