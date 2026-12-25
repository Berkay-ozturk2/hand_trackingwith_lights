"""Gerçek MediaPipe landmark akışını JSON'a kaydeder ve kayıttan oynatır.

Kayıt yalnızca bellekte liste ekler (kare süresini etkilemez); dosyaya yazma ayrı
iş parçacığında, kayıt bitince yapılır.
"""
import json
import os
import threading
import time
from datetime import datetime

import numpy as np

import config

FORMAT_VERSION = 1


class LandmarkRecorder:
    def __init__(self, directory=None, seconds=None):
        self._dir = directory or config.RECORD_DIR
        self._seconds = config.RECORD_SECONDS if seconds is None else seconds
        self._frames = []
        self._size = None
        self._start = None
        self._writer = None
        self._lock = threading.Lock()  # add() algılama iş parçacığında, start/stop ana döngüde çalışır
        self.last_path = None
        self.active = False

    def start(self, now=None):
        with self._lock:
            self._frames = []
            self._size = None
            self._start = time.perf_counter() if now is None else now
            self.active = True

    def add(self, now, raw, size):
        """raw: [(sağ/sol, (21, 2) piksel noktaları)]. Algılama iş parçacığından çağrılır."""
        if not self.active:
            return
        start = self._start
        hands = [(side, np.round(pts, 1)) for side, pts in raw]
        with self._lock:
            # Bu arada kayıt durduysa veya yenisi başladıysa kare ona ait değildir.
            if not self.active or start != self._start:
                return
            self._size = size
            self._frames.append((now - start, hands))

    @property
    def elapsed(self):
        return time.perf_counter() - self._start if self.active else 0.0

    def update(self):
        """Ana döngü her karede çağırır; süre dolunca kaydı bitirir. Biterse True döner."""
        if self.active and self.elapsed >= self._seconds:
            self.stop()
            return True
        return False

    def stop(self):
        with self._lock:
            if not self.active:
                return None
            self.active = False
            frames, size = self._frames, self._size or (config.FRAME_WIDTH, config.FRAME_HEIGHT)
            self._frames = []
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self._dir, f"hand_session_{stamp}.json")
        self.last_path = path
        self._writer = threading.Thread(target=self._write, args=(path, frames, size), daemon=True)
        self._writer.start()
        return path

    def wait(self):
        """Yazma bitene kadar bekler (test ve çıkış için)."""
        if self._writer is not None:
            self._writer.join()

    @staticmethod
    def _write(path, frames, size):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "version": FORMAT_VERSION,
            "width": int(size[0]),
            "height": int(size[1]),
            "frames": [
                {"t": round(t, 4),
                 "hands": [{"side": side, "points": np.asarray(pts).tolist()} for side, pts in raw]}
                for t, raw in frames
            ],
        }
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(data, handle, separators=(",", ":"))
        os.replace(path + ".tmp", path)


def load_recording(path):
    """JSON kaydını [(t, [(side, (21, 2) float32)])] olarak okur."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported recording version: {data.get('version')}")
    frames = [
        (frame["t"], [(hand["side"], np.array(hand["points"], dtype=np.float32)) for hand in frame["hands"]])
        for frame in data["frames"]
    ]
    return frames, (data["width"], data["height"])


def replay(path):
    """Kaydı detector hattından (hands_from_landmarks + HandTrackBook) geçirir; (t, hands) üretir."""
    from detector import HandTrackBook, hands_from_landmarks

    frames, _ = load_recording(path)
    book = HandTrackBook()
    for t, raw in frames:
        yield t, book.update(hands_from_landmarks(raw), t)
