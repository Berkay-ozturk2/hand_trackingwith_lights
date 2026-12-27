"""Opsiyonel Studio Matting segmenter arka ucu: Robust Video Matting (RVM, ONNX Runtime).

Tekrarlamalı gizli durumlar (r1..r4) sayesinde saç ve omuz kenarlarında titreşimsiz sürekli
alpha matte (0..1) üretir. onnxruntime kurulu değilse veya model dosyası yoksa create_segmenter_backend
tarafından otomatik olarak MediaPipe segmentere düşülür.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import config

logger = logging.getLogger(__name__)

_PREFERRED_PROVIDERS: tuple[str, ...] = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)
_OUTPUT_NAMES: list[str] = ["pha", "r1o", "r2o", "r3o", "r4o"]


def _select_providers(available: Sequence[str], requested: Sequence[str] | None = None) -> list[str]:
    """Kullanılabilir ONNX Runtime sağlayıcıları içinden en hızlısını (GPU -> CPU) seçer."""
    avail_set = set(available)
    if requested is not None:
        chosen = [p for p in requested if p in avail_set]
        if chosen:
            return chosen
    chosen = [p for p in _PREFERRED_PROVIDERS if p in avail_set]
    return chosen or list(available) or ["CPUExecutionProvider"]


class RvmSegmenterBackend:
    """Robust Video Matting (MobileNetV3 ONNX) arka ucu (SegmenterBackend protokolü)."""

    is_matte: bool = True  # sürekli alpha matte: ek eşik sıkıştırma/bulanıklaştırma gerekmez

    def __init__(
        self,
        model_path: str | Path,
        downsample_ratio: float | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"RVM modeli bulunamadı: {path}. İndirmek için: python download_models.py --rvm"
            )
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise ImportError(
                "RVM segmenter için onnxruntime gerekli: "
                "pip install onnxruntime (Windows GPU için: pip install onnxruntime-directml)"
            ) from error

        selected = _select_providers(ort.get_available_providers(), providers)
        self._session: Any = ort.InferenceSession(str(path), providers=selected)
        active = self._session.get_providers()
        self.provider: str = active[0] if active else selected[0]

        # Model hassasiyetini otomatik algıla (fp16 veya fp32); downsample_ratio her zaman fp32 olmalı.
        src_type = str(self._session.get_inputs()[0].type)
        self._dtype = np.float16 if "float16" in src_type else np.float32
        ratio = config.RVM_DOWNSAMPLE_RATIO if downsample_ratio is None else float(downsample_ratio)
        self._downsample = np.array([min(max(ratio, 0.1), 1.0)], dtype=np.float32)

        self._rec: list[np.ndarray] = []
        self._last_shape: tuple[int, int] | None = None
        self.reset()
        logger.info("RVM studio segmenter hazır: %s (%s, %s)",
                    path.name, self.provider, self._dtype.__name__)

    def reset(self) -> None:
        """Tekrarlamalı zamansal belleği (r1..r4) sıfırlar."""
        self._rec = [np.zeros((1, 1, 1, 1), dtype=self._dtype) for _ in range(4)]
        self._last_shape = None

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 RGB kareden (H, W) float32 0..1 sürekli alpha matte üretir."""
        shape = (int(rgb.shape[0]), int(rgb.shape[1]))
        if self._last_shape is not None and self._last_shape != shape:
            self.reset()
        self._last_shape = shape

        # [H, W, 3] uint8 -> [1, 3, H, W] float32/float16 (0..1)
        src = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=self._dtype)
        src *= self._dtype(1.0 / 255.0)
        inputs = {
            "src": src,
            "r1i": self._rec[0],
            "r2i": self._rec[1],
            "r3i": self._rec[2],
            "r4i": self._rec[3],
            "downsample_ratio": self._downsample,
        }
        pha, r1o, r2o, r3o, r4o = self._session.run(_OUTPUT_NAMES, inputs)
        self._rec = [r1o, r2o, r3o, r4o]
        return np.clip(np.asarray(pha[0, 0], dtype=np.float32), 0.0, 1.0)

    def close(self) -> None:
        self._rec = []
        self._session = None
