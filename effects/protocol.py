"""Görsel efektler için birleşik arayüz sözleşmesi (VisualEffect) ve kare bağlamı (FrameContext)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

LightSource = tuple[float, float, tuple[float, float, float], float, float, float]


@dataclass(frozen=True)
class FrameContext:
    """Bir karenin efektlere aktarılan değişmez bağlamı."""

    dt: float
    frame_size: tuple[int, int]
    control: Any
    hands: tuple[Any, ...] = ()
    person_mask: np.ndarray | None = None
    audio_state: Any = None
    is_new_beat: bool = False
    lantern_level: float = 0.0


@runtime_checkable
class VisualEffect(Protocol):
    """Yeni veya uyarlanan görsel efekt katmanlarının ortak protokolü."""

    @property
    def light_source(self) -> LightSource | None:
        """Efektin çevre aydınlatma katkısı; yoksa None."""
        ...

    def update_frame(self, ctx: FrameContext) -> None:
        """Efektin fiziğini ve durumunu kare bağlamıyla ilerletir."""
        ...

    def draw_frame(self, frame: np.ndarray, ctx: FrameContext) -> None:
        """Efekti verilen BGR kare üzerine yerinde çizer."""
        ...
