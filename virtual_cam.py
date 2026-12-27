"""Sanal kamera çıkışı (pyvirtualcam). OpenCV'nin BGR karelerini doğrudan (veya RGB yedeğiyle) gönderir."""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


class VirtualCamera:
    def __init__(self) -> None:
        self._camera: Any = None
        self._bgr: bool = False

    @property
    def active(self) -> bool:
        return self._camera is not None

    def start(self, width: int, height: int) -> bool:
        """Yayını başlatır. Başaramazsa Türkçe uyarı yazar ve False döndürür."""
        try:
            import pyvirtualcam

            try:
                self._camera = pyvirtualcam.Camera(
                    width=width, height=height, fps=config.VIRTUAL_CAM_FPS,
                    fmt=pyvirtualcam.PixelFormat.BGR,
                )
                self._bgr = True
            except (AttributeError, TypeError, ValueError):
                self._camera = pyvirtualcam.Camera(
                    width=width, height=height, fps=config.VIRTUAL_CAM_FPS,
                )
                self._bgr = False
        except Exception as error:  # sürücü yok, kilitli veya paket eksik
            logger.warning(
                "UYARI: Sanal kamera başlatılamadı.\n"
                "  - OBS Studio kurulu mu? (OBS Virtual Camera sürücüsü onunla gelir)\n"
                "  - OBS'te 'Sanal Kamerayı Başlat' açıksa durdurun.\n"
                "  - Sanal kamerayı kullanan başka bir yayın programı varsa kapatın.\n"
                "  Ayrıntı: %s",
                error,
            )
            return False
        logger.info("Sanal kamera yayında: %s (%dx%d, %s)",
                    self._camera.device, width, height, "BGR" if self._bgr else "RGB")
        return True

    def send(self, frame: np.ndarray) -> bool:
        """BGR kareyi gönderir. Yayın koparsa kapatır ve False döndürür."""
        # Önizleme ayna görüntüsüdür; karşı taraf gerçek webcam gibi düz görmeli.
        if config.MIRROR != config.VIRTUAL_CAM_MIRROR:
            frame = cv2.flip(frame, 1)
        payload = frame if self._bgr else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            self._camera.send(payload)
        except Exception as error:
            logger.warning("UYARI: Sanal kamera yayını kesildi. Ayrıntı: %s", error)
            self.close()
            return False
        return True

    def close(self) -> None:
        if self._camera is None:
            return
        camera, self._camera = self._camera, None
        self._bgr = False
        camera.close()
        logger.info("Sanal kamera yayını kapatıldı.")
