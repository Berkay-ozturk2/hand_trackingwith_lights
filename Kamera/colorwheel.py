"""RGB renk tekeri: açı -> Hue, merkezden uzaklık -> Saturation.

Hue 0 (kırmızı) sağdadır ve ekranda saat yönünün tersine artar.
"""

import colorsys
import math
from functools import lru_cache

import cv2
import numpy as np

import config


def pick(dx, dy, radius=config.WHEEL_RADIUS):
    """Merkeze göre (dx, dy) noktasının (R, G, B) rengi; tekerlek dışında None."""
    distance = math.hypot(dx, dy)
    if distance > radius:
        return None
    hue = math.atan2(-dy, dx) / (2 * math.pi) % 1.0
    low = config.WHEEL_MIN_SATURATION
    saturation = low + (1.0 - low) * distance / radius
    return tuple(round(value * 255) for value in colorsys.hsv_to_rgb(hue, saturation, 1.0))


@lru_cache(maxsize=2)
def wheel_image(radius):
    """(BGR tekerlek, uint8 daire maskesi); bir kez üretilip önbellekten verilir."""
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    dx, dy = np.meshgrid(offsets, offsets)
    distance = np.hypot(dx, dy)
    low = config.WHEEL_MIN_SATURATION
    hsv = np.dstack((
        np.degrees(np.arctan2(-dy, dx)) % 360.0,
        low + (1.0 - low) * np.minimum(distance / radius, 1.0),
        np.ones_like(distance),
    )).astype(np.float32)
    image = cv2.convertScaleAbs(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), alpha=255.0)
    mask = (distance <= radius).astype(np.uint8) * 255
    return image, mask
