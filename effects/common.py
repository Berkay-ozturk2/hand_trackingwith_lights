"""Efekt modüllerinin ortak sabitleri ve yardımcıları."""

import math

import cv2
import numpy as np

TAU = 2.0 * math.pi


def _vivid(bgr):
    """Rengi canlılaştırır (doygunluk ve parlaklık yükseltilir)."""
    hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(np.int32)
    hsv[1] = max(hsv[1], 170)
    hsv[2] = 255
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])


def theme_color(control):
    """Seçili ışık renginden kelebek rengi (B, G, R); renk belirsizse None (doğal ışık gibi)."""
    region = control.selected
    custom = (region or control).custom_rgb
    if custom is not None:
        return _vivid(tuple(custom[::-1]))
    mode = region.mode if region else control.mode
    rim = np.array(mode.rim, np.float32)
    if rim.max() - rim.min() < 60:  # gri tonlu mod
        return None
    return _vivid(tuple(int(v) for v in rim))


def _bake_glow(radius, profile):
    """(2r+1, 2r+1) 3 kanallı uint8 radyal parlama; profile(d) 0..1, d = merkezden uzaklık / r."""
    radius = max(int(radius), 2)
    axis = np.arange(-radius, radius + 1, dtype=np.float32) / radius
    dist = np.sqrt(axis[None, :] ** 2 + axis[:, None] ** 2)
    alpha = np.clip(profile(dist), 0.0, 1.0)
    alpha[dist > 1.0] = 0.0
    return cv2.merge([np.round(alpha * 255.0).astype(np.uint8)] * 3)
