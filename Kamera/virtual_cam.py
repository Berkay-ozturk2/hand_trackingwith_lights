"""Sanal kamera çıkışı (pyvirtualcam). OpenCV'nin BGR karelerini RGB olarak gönderir."""

import cv2

import config


class VirtualCamera:
    def __init__(self):
        self._camera = None

    @property
    def active(self):
        return self._camera is not None

    def start(self, width, height):
        """Yayını başlatır. Başaramazsa Türkçe uyarı basar ve False döndürür."""
        try:
            import pyvirtualcam

            self._camera = pyvirtualcam.Camera(
                width=width, height=height, fps=config.VIRTUAL_CAM_FPS
            )
        except Exception as error:  # sürücü yok, kilitli veya paket eksik
            print(
                "UYARI: Sanal kamera başlatılamadı.\n"
                "  - OBS Studio kurulu mu? (OBS Virtual Camera sürücüsü onunla gelir)\n"
                "  - OBS'te 'Sanal Kamerayı Başlat' açıksa durdurun.\n"
                "  - Sanal kamerayı kullanan başka bir yayın programı varsa kapatın.\n"
                f"  Ayrıntı: {error}"
            )
            return False
        print(f"Sanal kamera yayında: {self._camera.device} ({width}x{height})")
        return True

    def send(self, frame):
        """BGR kareyi gönderir. Yayın koparsa kapatır ve False döndürür."""
        # Önizleme ayna görüntüsüdür; karşı taraf gerçek webcam gibi düz görmeli.
        if config.MIRROR != config.VIRTUAL_CAM_MIRROR:
            frame = cv2.flip(frame, 1)
        try:
            self._camera.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        except Exception as error:
            print(f"UYARI: Sanal kamera yayını kesildi. Ayrıntı: {error}")
            self.close()
            return False
        return True

    def close(self):
        if self._camera is None:
            return
        camera, self._camera = self._camera, None
        camera.close()
        print("Sanal kamera yayını kapatıldı.")
