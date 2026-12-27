"""El algılama ve kişi segmentasyonu için soyut arka uç protokolleri (legacy mp.solutions & MediaPipe Tasks)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Protocol, runtime_checkable

import mediapipe as mp
import numpy as np

import config

logger = logging.getLogger(__name__)

# Sabit 21 eklemli el iskeleti bağlantıları (mp.solutions.hands.HAND_CONNECTIONS bağımlılığını kaldırır).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 5), (0, 17),
    (1, 2), (2, 3), (3, 4),
    (5, 6), (5, 9), (6, 7), (7, 8),
    (9, 10), (9, 13), (10, 11), (11, 12),
    (13, 14), (13, 17), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
)

# MediaPipe Tasks HandLandmarker (v0.10.5+) TensorsToClassificationCalculator'da 0->Right, 1->Left
# haritasını kullanır; legacy mp.solutions.hands (handedness.txt: 0->Left, 1->Right) ile aynı
# palm_facing / handedness sözleşmesini korumak için etiket ters çevrilir.
_TASKS_HANDEDNESS_MAP: dict[str, str] = {"Left": "Right", "Right": "Left"}


class _MonotonicClockMs:
    """RunningMode.VIDEO için kesin monotonik artan milisaniye zaman damgası üreticisi."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._last_ts = 0

    def next_ms(self) -> int:
        ts = int(self._clock() * 1000.0)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts


@runtime_checkable
class HandDetectorBackend(Protocol):
    """RGB kareden [(sağ/sol etiketi, (21, 2) piksel noktaları)] üreten el algılayıcı sözleşmesi."""

    def detect(self, rgb: np.ndarray, output_width: int, output_height: int) -> list[tuple[str | None, np.ndarray]]:
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class SegmenterBackend(Protocol):
    """Küçültülmüş RGB kareden (H, W) float32 0..1 kişi olasılık maskesi üreten segmenter sözleşmesi."""

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        ...

    def close(self) -> None:
        ...


class LegacyHandsBackend:
    """Klasik mp.solutions.hands.Hands arka ucu."""

    def __init__(
        self,
        tracking_confidence: float,
        max_hands: int,
        detection_confidence: float | None = None,
        model_complexity: int | None = None,
    ) -> None:
        self._model = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=config.HAND_MODEL_COMPLEXITY if model_complexity is None else model_complexity,
            min_detection_confidence=(
                config.MIN_DETECTION_CONFIDENCE if detection_confidence is None else detection_confidence
            ),
            min_tracking_confidence=tracking_confidence,
        )

    def detect(self, rgb: np.ndarray, output_width: int, output_height: int) -> list[tuple[str | None, np.ndarray]]:
        result = self._model.process(rgb)
        raw: list[tuple[str | None, np.ndarray]] = []
        sides = result.multi_handedness or ()
        for index, landmarks in enumerate(result.multi_hand_landmarks or ()):
            points = np.array(
                [(lm.x * output_width, lm.y * output_height) for lm in landmarks.landmark],
                dtype=np.float32,
            )
            side = sides[index].classification[0].label if index < len(sides) else None
            raw.append((side, points))
        return raw

    def close(self) -> None:
        self._model.close()


class TasksHandBackend:
    """Modern MediaPipe Tasks API (HandLandmarker, RunningMode.VIDEO) arka ucu."""

    def __init__(
        self,
        model_path: str | Path,
        tracking_confidence: float,
        max_hands: int,
        detection_confidence: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"HandLandmarker modeli bulunamadı: {path}. İndirmek için: python download_models.py"
            )
        from mediapipe.tasks.python import BaseOptions, vision

        det_conf = config.MIN_DETECTION_CONFIDENCE if detection_confidence is None else detection_confidence
        # model_asset_buffer: MediaPipe C++ yol çözümleyicisinin Windows mutlak yol / Unicode hatasını önler.
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=det_conf,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._timestamps = _MonotonicClockMs(clock)

    def detect(self, rgb: np.ndarray, output_width: int, output_height: int) -> list[tuple[str | None, np.ndarray]]:
        contig = np.ascontiguousarray(rgb, dtype=np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contig)
        result = self._landmarker.detect_for_video(image, self._timestamps.next_ms())
        raw: list[tuple[str | None, np.ndarray]] = []
        sides = result.handedness or ()
        for index, landmarks in enumerate(result.hand_landmarks or ()):
            points = np.array(
                [(lm.x * output_width, lm.y * output_height) for lm in landmarks],
                dtype=np.float32,
            )
            raw_label = sides[index][0].category_name if index < len(sides) and sides[index] else None
            side = _TASKS_HANDEDNESS_MAP.get(raw_label, raw_label) if raw_label is not None else None
            raw.append((side, points))
        return raw

    def close(self) -> None:
        self._landmarker.close()


class LegacySegmenterBackend:
    """Klasik mp.solutions.selfie_segmentation.SelfieSegmentation arka ucu."""

    def __init__(self, model_selection: int | None = None) -> None:
        self._model = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=config.SEGMENTATION_MODEL if model_selection is None else model_selection
        )

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        return self._model.process(rgb).segmentation_mask

    def close(self) -> None:
        self._model.close()


class TasksSegmenterBackend:
    """Modern MediaPipe Tasks API (ImageSegmenter, selfie_segmenter_landscape, RunningMode.VIDEO) arka ucu."""

    def __init__(
        self,
        model_path: str | Path,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Selfie segmenter modeli bulunamadı: {path}. İndirmek için: python download_models.py"
            )
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._timestamps = _MonotonicClockMs(clock)
        labels = [str(label).lower() for label in getattr(self._segmenter, "labels", ()) or ()]
        self._person_index = 1 if len(labels) >= 2 and labels[0] == "background" else 0

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        contig = np.ascontiguousarray(rgb, dtype=np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contig)
        result = self._segmenter.segment_for_video(image, self._timestamps.next_ms())
        masks = result.confidence_masks or ()
        if not masks:
            return np.zeros(contig.shape[:2], dtype=np.float32)
        idx = self._person_index if self._person_index < len(masks) else 0
        return np.array(masks[idx].numpy_view(), dtype=np.float32, copy=True)

    def close(self) -> None:
        self._segmenter.close()


def create_hand_backend(
    backend: str | None = None,
    *,
    tracking_confidence: float,
    max_hands: int,
    model_path: str | Path | None = None,
) -> HandDetectorBackend:
    """Seçili el algılayıcı arka ucunu oluşturur; Tasks modeli eksikse uyarı verip legacy'ye düşer."""
    chosen = (config.VISION_BACKEND if backend is None else backend).lower()
    if chosen == "tasks":
        path = Path(config.HAND_LANDMARKER_MODEL if model_path is None else model_path)
        try:
            return TasksHandBackend(path, tracking_confidence=tracking_confidence, max_hands=max_hands)
        except FileNotFoundError as error:
            logger.warning("UYARI: %s — legacy el algılayıcıya dönülüyor.", error)
    return LegacyHandsBackend(tracking_confidence=tracking_confidence, max_hands=max_hands)


def create_segmenter_backend(
    backend: str | None = None,
    *,
    model_path: str | Path | None = None,
    segmenter: str | None = None,
) -> SegmenterBackend:
    """Seçili kişi segmenter arka ucunu oluşturur; RVM/Tasks eksikse uyarı verip güvenli yedeğe düşer.

    `backend`: 'legacy' | 'tasks' | 'rvm' (verilmezse `segmenter` ve `config.SEGMENTER_BACKEND` / `VISION_BACKEND` kullanılır).
    """
    seg_choice = (config.SEGMENTER_BACKEND if segmenter is None else segmenter).lower()
    want_rvm = (backend is not None and backend.lower() == "rvm") or (backend is None and seg_choice == "rvm")
    if want_rvm:
        from vision.rvm import RvmSegmenterBackend

        rvm_path = Path(config.RVM_MODEL if model_path is None else model_path)
        try:
            return RvmSegmenterBackend(rvm_path)
        except (ImportError, FileNotFoundError, RuntimeError, OSError) as error:
            logger.warning("UYARI: %s — MediaPipe segmentere dönülüyor.", error)
            model_path = None  # MediaPipe yedeği kendi model yolunu kullansın

    chosen = (config.VISION_BACKEND if backend is None or backend.lower() == "rvm" else backend).lower()
    if chosen == "tasks":
        path = Path(config.SELFIE_SEGMENTER_MODEL if model_path is None else model_path)
        try:
            return TasksSegmenterBackend(path)
        except FileNotFoundError as error:
            logger.warning("UYARI: %s — legacy segmentere dönülüyor.", error)
    return LegacySegmenterBackend()
