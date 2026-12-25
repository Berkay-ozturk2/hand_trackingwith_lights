"""Kelebek parçacıkları ve kanat sprite'ları."""

import math

import cv2
import numpy as np

import config

from .common import TAU, theme_color

_LOBE_POINTS = 14


def _lobe(center, axes, tilt):
    """Eğik elips kanat lobu: (_LOBE_POINTS, 2) birim koordinat."""
    angles = np.linspace(0.0, TAU, _LOBE_POINTS, endpoint=False)
    x, y = axes[0] * np.cos(angles), axes[1] * np.sin(angles)
    cos, sin = math.cos(tilt), math.sin(tilt)
    return np.stack((center[0] + x * cos - y * sin, center[1] + x * sin + y * cos), axis=1)


def _wings(lobes):
    """Sağ üst/alt lobları aynalayıp 4 kanat lobu üretir: (4, N, 2)."""
    right = [_lobe(*lobe) for lobe in lobes]
    left = [r * (-1.0, 1.0) for r in right]
    return np.array([right[0], left[0], right[1], left[1]], np.float32)


# Üst kanatlar büyük, alt kanatlar küçük; ikinci takım aynı lobların iç parlak bölgesi.
_OUTER = _wings((((0.52, -0.38), (0.52, 0.42), -0.45), ((0.36, 0.42), (0.34, 0.28), 0.5)))
_INNER = _wings((((0.52, -0.38), (0.26, 0.20), -0.45), ((0.36, 0.42), (0.16, 0.13), 0.5)))
_SPREAD_STEPS = 10  # kanat açıklığı bu kadar adımda önceden çizilir
_SIZE_BUCKETS = 4  # kelebek boyu bu kadar boy sınıfına yuvarlanır


def _bake(size, spread):
    """Tek bir kanat açıklığının sprite'ı: (alfa, parlak bölge, merkez x, merkez y).

    Alfa; dört kanat lobunu, gövdeyi, altındaki parıltı izini ve bulanık parıltıyı içerir.
    İkisi de 3 kanallı uint8'dir (renkle kanal kanal çarpılır).
    """
    pad = int(size * 0.45) + 3
    half_w = int(size * 1.1) + pad
    up = int(size * 0.95) + pad
    down = int(size * 2.3) + pad  # altta iz için yer
    shape = (up + down, 2 * half_w)
    alpha = np.zeros(shape, np.uint8)
    shine = np.zeros(shape, np.uint8)
    origin = np.array((half_w, up), np.float32)
    scale = np.array((size * spread, size), np.float32)
    for lobes, target in ((_OUTER, alpha), (_INNER, shine)):
        polygons = [(lobe * scale + origin).astype(np.int32) for lobe in lobes]
        cv2.fillPoly(target, polygons, 255, cv2.LINE_AA)
    body = max(1, round(1.6 * config.UI_SCALE))
    top, bottom = (half_w, int(up - size * 0.5)), (half_w, int(up + size * 0.55))
    for target in (alpha, shine):
        cv2.line(target, top, bottom, 255, body, cv2.LINE_AA)
    # Parıltı izi: gövdenin altında sönen çizgi
    trail = np.zeros(shape, np.uint8)
    steps = 6
    for k in range(steps):
        a = (half_w, int(up + size * 0.55 + k * size * 0.28))
        b = (half_w, int(up + size * 0.55 + (k + 1) * size * 0.28))
        cv2.line(trail, a, b, int(120 * (1 - k / steps)), max(1, round(2 * config.UI_SCALE)), cv2.LINE_AA)
    alpha = cv2.max(alpha, trail)
    kernel = (int(size * 0.5) | 1) + 2
    glow = cv2.GaussianBlur(alpha, (kernel, kernel), 0)
    alpha = cv2.addWeighted(alpha, 1.0, glow, 0.7, 0.0)
    shine = cv2.multiply(shine, alpha, scale=1.0 / 255.0)  # parlak bölge alfa ile sınırlı
    return (cv2.merge([alpha] * 3), cv2.merge([shine] * 3), half_w, up)


class ButterflyParticleSystem:
    """En fazla BUTTERFLY_MAX_COUNT kelebeği yöneten, kare başına hafif parçacık sistemi."""

    def __init__(self, seed=None):
        self._rng = np.random.default_rng(seed)
        self._carry = 0.0
        self._count = 0
        n = config.BUTTERFLY_MAX_COUNT
        # Parçacık başına sütunlar; dizi başına bir değer
        self._origin = np.zeros((n, 2), np.float32)
        self._age = np.zeros(n, np.float32)
        self._life = np.ones(n, np.float32)
        self._rise = np.zeros(n, np.float32)
        self._sway = np.zeros((n, 3), np.float32)  # genlik, frekans, faz
        self._flap = np.zeros((n, 2), np.float32)  # frekans, faz
        self._color = np.zeros((n, 3), np.uint8)
        self._bucket = np.zeros(n, np.int32)
        low, high = config.BUTTERFLY_SIZE
        self._sizes = np.linspace(low, high, _SIZE_BUCKETS)
        # sprite'lar açılışta bir kez çizilir: [boy sınıfı][kanat açıklığı adımı]
        self._sprites = [
            [_bake(size, 0.2 + 0.8 * (step + 0.5) / _SPREAD_STEPS) for step in range(_SPREAD_STEPS)]
            for size in self._sizes
        ]

    @property
    def count(self):
        return self._count

    def clear(self):
        self._count = 0
        self._carry = 0.0

    def update(self, dt, control):
        """Parçacıkları ilerletir, kelebek pozu sürüyorsa yenilerini üretir."""
        dt = min(max(dt, 0.0), 0.1)
        if control.lights_off:
            self.clear()  # yalnızca ışıklar tamamen kapanınca durur
            return
        n = self._count
        self._age[:n] += dt
        alive = self._age[:n] < self._life[:n]
        if not alive.all():
            keep = np.flatnonzero(alive)
            for column in (self._origin, self._age, self._life, self._rise, self._sway,
                           self._flap, self._bucket, self._color):
                column[:len(keep)] = column[keep]
            self._count = len(keep)

        if not (control.butterfly and control.butterfly_origin is not None):
            self._carry = 0.0
            return
        intensity = min(max(control.flap_intensity, 0.0), 1.0)
        rate = config.BUTTERFLY_RATE_MIN + (config.BUTTERFLY_RATE_MAX - config.BUTTERFLY_RATE_MIN) * intensity
        self._carry += rate * dt
        spawn = int(self._carry)
        self._carry -= spawn
        theme = theme_color(control)
        for _ in range(spawn):
            if self._count >= config.BUTTERFLY_MAX_COUNT:
                break
            self._spawn(control, theme)

    def _spawn(self, control, theme):
        rng, i = self._rng, self._count
        tips = control.butterfly_tips
        # Yarısı iki başparmağın birleştiği noktadan, kalanı parmak uçlarından
        if tips and rng.random() < 0.5:
            x, y = tips[rng.integers(len(tips))]
        else:
            x, y = control.butterfly_origin
        self._origin[i] = (x + rng.normal(0, 6 * config.UI_SCALE), y + rng.normal(0, 6 * config.UI_SCALE))
        self._age[i] = 0.0
        self._life[i] = rng.uniform(*config.BUTTERFLY_LIFE)
        self._rise[i] = rng.uniform(*config.BUTTERFLY_RISE)
        self._sway[i] = (rng.uniform(*config.BUTTERFLY_SWAY), rng.uniform(*config.BUTTERFLY_SWAY_HZ),
                         rng.uniform(0, TAU))
        self._flap[i] = (rng.uniform(*config.BUTTERFLY_FLAP_HZ), rng.uniform(0, TAU))
        self._bucket[i] = rng.integers(_SIZE_BUCKETS)
        if theme is not None and rng.random() < config.BUTTERFLY_THEME_SHARE:
            color = theme
        else:
            color = config.BUTTERFLY_PALETTE[rng.integers(len(config.BUTTERFLY_PALETTE))]
        self._color[i] = color
        self._count += 1

    def draw(self, frame):
        """Kelebekleri karenin üzerine, her biri kendi ROI'sinde uint8 harmanlamayla çizer."""
        n = self._count
        if n == 0:
            return
        age = self._age[:n]
        # Konum, kanat açıklığı ve sönme tüm parçacıklar için tek seferde (vektörel) hesaplanır
        sway = self._sway[:n]
        xs = self._origin[:n, 0] + sway[:, 0] * np.sin(TAU * sway[:, 1] * age + sway[:, 2])
        ys = self._origin[:n, 1] - self._rise[:n] * age
        flap = self._flap[:n]
        spread = 0.2 + 0.8 * np.abs(np.sin(TAU * flap[:, 0] * age + flap[:, 1]))
        steps = np.minimum((spread * _SPREAD_STEPS).astype(np.int32), _SPREAD_STEPS - 1)
        life = self._life[:n]
        fade_in = np.minimum(age / config.BUTTERFLY_FADE_IN, 1.0)
        t = np.clip((life - age) / config.BUTTERFLY_FADE_OUT, 0.0, 1.0)
        fades = fade_in * t * t * (3.0 - 2.0 * t)  # smoothstep: ömür bitince yumuşakça söner
        buckets = self._bucket[:n]
        for i in range(n):
            if fades[i] > 0.01:
                self._blit(frame, self._sprites[buckets[i]][steps[i]], int(xs[i]), int(ys[i]),
                           float(fades[i]), self._color[i])

    @staticmethod
    def _blit(frame, sprite, x, y, fade, color):
        """Sprite'ı (x, y) merkezli, yalnızca kendi kutusunda karenin üzerine harmanlar."""
        alpha, highlight, cx, cy = sprite
        height, width = frame.shape[:2]
        sh, sw = alpha.shape[:2]
        left, top = x - cx, y - cy
        x1, y1 = max(left, 0), max(top, 0)
        x2, y2 = min(left + sw, width), min(top + sh, height)
        if x2 <= x1 or y2 <= y1:
            return
        window = (slice(y1 - top, y2 - top), slice(x1 - left, x2 - left))
        area = frame[y1:y2, x1:x2]
        # out = roi * (1 - alpha*fade) + alpha*renk*fade + parlak_bölge*açık_ton*fade
        inverse = cv2.convertScaleAbs(alpha[window], alpha=-fade, beta=255.0)
        base = cv2.multiply(area, inverse, scale=1.0 / 255.0)
        b, g, r = (float(c) for c in color)
        tone = cv2.multiply(alpha[window], (b * fade, g * fade, r * fade, 0.0), scale=1.0 / 255.0)
        lift = (0.55 * (255 - b) * fade, 0.55 * (255 - g) * fade, 0.55 * (255 - r) * fade, 0.0)
        shine = cv2.multiply(highlight[window], lift, scale=1.0 / 255.0)
        cv2.add(base, tone, dst=base)
        cv2.add(base, shine, dst=area)
