"""Efekt modüllerinin ortak sabitleri ve yardımcıları."""

import colorsys
import math

import cv2
import numpy as np

import config

TAU = 2.0 * math.pi
_SHIFT = 4  # cv2 çizimlerinde alt piksel hassasiyeti (1/16)


def _vivid(bgr):
    """Rengi canlılaştırır (doygunluk ve parlaklık yükseltilir)."""
    hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(np.int32)
    hsv[1] = max(hsv[1], 170)
    hsv[2] = 255
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])


def theme_color(control):
    """Seçili ışık renginden canlı efekt rengi (B, G, R); renk belirsizse None (doğal ışık gibi)."""
    region = control.selected
    custom = (region or control).custom_rgb
    if custom is not None:
        return _vivid(tuple(custom[::-1]))
    mode = region.mode if region else control.mode
    rim = np.array(mode.rim, np.float32)
    if rim.max() - rim.min() < 60:  # gri tonlu mod
        return None
    return _vivid(tuple(int(v) for v in rim))


def shift_hue(bgr, turn):
    """(B, G, R) rengin tonunu `turn` tam tur kadar kaydırır."""
    h, s, v = colorsys.rgb_to_hsv(*(float(c) / 255.0 for c in reversed(bgr)))
    rgb = colorsys.hsv_to_rgb((h + turn) % 1.0, s, v)
    return np.array(rgb[::-1], np.float32) * 255.0


def spectrum_of(audio):
    """16 bant; AudioState'te spektrum yoksa bas/mid/tiz değerlerinden türetilir."""
    bands = config.AUDIO_SPECTRUM_BANDS
    if len(audio.spectrum) == bands:
        return np.array(audio.spectrum, np.float32)
    anchors = np.array((0.15, 0.5, 0.85)) * (bands - 1)
    return np.interp(np.arange(bands), anchors,
                     (audio.bass, audio.mid, audio.treble)).astype(np.float32)


def draw_polyline(layer, points, color, thickness, line_type=cv2.LINE_AA):
    """(N, 2) noktalardan alt piksel hassasiyetli çizgi; kalınlık piksel, en az 1."""
    points = np.round(points * (1 << _SHIFT)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(layer, [points], False, np.clip(color, 0, 255).tolist(),
                  max(1, round(thickness)), line_type, _SHIFT)


def draw_disc(layer, center, radius, color, line_type=cv2.LINE_AA):
    """Alt piksel hassasiyetli dolu daire."""
    unit = 1 << _SHIFT
    cv2.circle(layer, tuple(int(round(v * unit)) for v in center), max(int(radius * unit), unit),
               np.clip(color, 0, 255).tolist(), -1, line_type, _SHIFT)


def neon_light(sharp, small, sigma, gain, shade, light_dst=None, keep_dst=None):
    """Keskin katman ile küçültülmüş hale katmanından (ışık, zemin payı) üretir; add_light ile eklenir.

    Zemin ışığın altında en çok `shade` oranında kısılır: neon parlak duvarda beyaza boğulmaz.
    Zemin karartma maskesi yumuşak olduğundan küçük katmanda hesaplanıp büyütülür.
    """
    halo_small = cv2.GaussianBlur(small, (0, 0), sigma)
    size = sharp.shape[1::-1]
    halo = cv2.resize(halo_small, size, dst=light_dst, interpolation=cv2.INTER_LINEAR)
    gray_small = cv2.cvtColor(cv2.max(halo_small, small), cv2.COLOR_BGR2GRAY)
    keep_small = cv2.convertScaleAbs(gray_small, alpha=-shade, beta=255.0)
    keep_small_bgr = cv2.cvtColor(keep_small, cv2.COLOR_GRAY2BGR)
    keep = cv2.resize(keep_small_bgr, size, dst=keep_dst, interpolation=cv2.INTER_LINEAR)
    light = cv2.addWeighted(sharp, 1.0, halo, gain, 0.0, dst=halo)
    return light, keep


def add_light(area, light, keep):
    """neon_light() katmanını kare parçasına yerinde (ek bellek ayırmadan) ekler."""
    cv2.multiply(area, keep, dst=area, scale=1.0 / 255.0)
    cv2.add(area, light, dst=area)


def _bake_glow(radius, profile):
    """(2r+1, 2r+1) 3 kanallı uint8 radyal parlama; profile(d) 0..1, d = merkezden uzaklık / r."""
    radius = max(int(radius), 2)
    axis = np.arange(-radius, radius + 1, dtype=np.float32) / radius
    dist = np.sqrt(axis[None, :] ** 2 + axis[:, None] ** 2)
    alpha = np.clip(profile(dist), 0.0, 1.0)
    alpha[dist > 1.0] = 0.0
    return cv2.merge([np.round(alpha * 255.0).astype(np.uint8)] * 3)
