"""Görsel efektler: kelebek parçacıkları ve Işık Paslaşma (Light Orb Pass) topu.

Her parçacık yalnızca kendi küçük sınırlayıcı kutusunda (ROI) uint8 harmanlamayla çizilir;
tüm kare üzerinde işlem yapılmaz.
"""

import math
from collections import deque
from enum import Enum
from typing import NamedTuple

import cv2
import numpy as np

import config
from detector import OPEN_POSES, Gesture

TAU = 2.0 * math.pi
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


class OrbState(Enum):
    OFF = "OFF"
    HELD = "HELD"  # bir elin avuç merkezinde
    FLYING = "FLYING"  # serbest uçuşta
    SWARM = "SWARM"  # kristallere ayrılmış (CRYSTAL_SWARM)
    TORNADO = "TORNADO"  # elin üzerinde dönen konik sarmal (CRYSTAL_TORNADO)


def _segment_distance(point, start, end):
    """point'in start-end doğru parçasına en kısa uzaklığı (hızlı top kareler arasında geçmesin)."""
    px, py = point
    ax, ay = start
    dx, dy = end[0] - ax, end[1] - ay
    length = dx * dx + dy * dy
    t = 0.0 if length < 1e-9 else min(max(((px - ax) * dx + (py - ay) * dy) / length, 0.0), 1.0)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _bake_glow(radius, profile):
    """(2r+1, 2r+1) 3 kanallı uint8 radyal parlama; profile(d) 0..1, d = merkezden uzaklık / r."""
    radius = max(int(radius), 2)
    axis = np.arange(-radius, radius + 1, dtype=np.float32) / radius
    dist = np.sqrt(axis[None, :] ** 2 + axis[:, None] ** 2)
    alpha = np.clip(profile(dist), 0.0, 1.0)
    alpha[dist > 1.0] = 0.0
    return cv2.merge([np.round(alpha * 255.0).astype(np.uint8)] * 3)


_FACETS = {
    4: ([[0, 1, 2], [0, 2, 3]],),
    5: ([[0, 1, 2], [0, 2, 3, 4]], [[0, 1, 2], [0, 2, 3], [0, 3, 4]]),
    6: ([[0, 1, 2], [0, 2, 3, 4], [0, 4, 5]],),
}
_LIGHT_DIR = np.array([-0.55, -0.835], np.float32)  # ışığın geldiği yön (sol-üst)


def _shard(rng, m):
    """m köşeli, keskin açılı, asimetrik ve uzatılmış kırık cam parçası (birim uzayda köşeler)."""
    ang = np.arange(m) * TAU / m + rng.uniform(0, TAU) + rng.uniform(-0.38, 0.38, m) * TAU / m
    ang.sort()
    rad = rng.uniform(0.5, 1.2, m)
    rad[rng.integers(0, m)] = 1.35  # tek keskin uç
    pts = np.stack([np.cos(ang) * rad, np.sin(ang) * rad], 1)
    th = rng.uniform(0, math.pi)
    u = np.array([math.cos(th), math.sin(th)])
    pts = pts + np.outer(pts @ u * (rng.uniform(1.0, 1.8) - 1.0), u)  # u ekseninde uzat
    return (pts * (1.5 / np.sqrt((pts ** 2).sum(1)).max())).astype(np.float32)


class CrystalSwarm:
    """Kristal Sürüsü: elin yönlendirdiği holografik kırık cam parçaları (numpy ile vektörel fizik).

    3 katman: (1) 1/4 ölçekli yumuşak katman: arka plan bokeh/prizma tozu, kristal parlamaları ve
    ön plan bulanık büyük parçalar tek GaussianBlur ile; (2) net katman: yarı saydam fasetler,
    kromatik (camgöbeği/fuşya) kenarlar, specular çizgi ve glint noktaları. İki katman da tek bir
    ROI'de eklemeli (additive) olarak kareye bindirilir.
    """

    def __init__(self):
        n, s = config.ORB_CRYSTAL_COUNT, config.UI_SCALE
        rng = np.random.default_rng(11)
        self._rng = rng
        self.n = n
        self.pos = np.zeros((n, 2), np.float32)
        self.vel = np.zeros((n, 2), np.float32)
        low, high = config.ORB_CRYSTAL_SIZE
        self.size = rng.uniform(low, high, n).astype(np.float32) * s
        self.angle = rng.uniform(0, TAU, n).astype(np.float32)
        self.spin = rng.uniform(-5.0, 5.0, n).astype(np.float32)
        self.orbit_r = rng.uniform(35, 140, n).astype(np.float32) * s
        self.orbit_phase = rng.uniform(0, TAU, n).astype(np.float32)
        self.orbit_w = (rng.uniform(1.2, 2.4, n) * rng.choice([-1.0, 1.0], n)).astype(np.float32)
        self.tint = np.arange(n) % 3
        # Kırık cam geometrisi: 4-6 köşe, 2-3 üçgen/dörtgen faset
        self.nv = rng.integers(4, 7, n)
        self.sides = self.nv
        self.shape = np.zeros((n, 6, 2), np.float32)
        self._fac_owner, self._fac_idx = [], []
        for i in range(n):
            m = int(self.nv[i])
            pts = _shard(rng, m)
            self.shape[i, :m] = pts
            self.shape[i, m:] = pts[0]  # dolgu köşeleri: sıfır uzunlukta kenar
            options = _FACETS[m]
            for idx in options[int(rng.integers(0, len(options)))]:
                self._fac_owner.append(i)
                self._fac_idx.append(np.array(idx))
        self._fac_owner = np.array(self._fac_owner)
        self._fac_phase = rng.uniform(0, TAU, (len(self._fac_owner), 3)).astype(np.float32)
        self._chroma_phase = rng.uniform(0, TAU, n).astype(np.float32)
        self._glint_phase = rng.uniform(0, TAU, n).astype(np.float32)
        self._glint_vertex = (rng.integers(0, 6, n) % self.nv)
        # Arka plan bokeh tozu
        m = config.CRYSTAL_DUST_COUNT
        lo, hi = config.CRYSTAL_DUST_SIZE
        self.d_pos = np.zeros((m, 2), np.float32)
        self.d_vel = np.zeros((m, 2), np.float32)
        self.d_size = rng.uniform(lo, hi, m).astype(np.float32) * s
        self.d_off = (rng.normal(0, 1, (m, 2)) * np.array([1.0, 0.8]) * 120.0 * s).astype(np.float32)
        self.d_phase = rng.uniform(0, TAU, m).astype(np.float32)
        self.d_depth = rng.uniform(0.3, 1.0, m).astype(np.float32)
        self.d_col = np.arange(m) % 4  # primary, secondary, accent, specular
        # Kameraya en yakın birkaç toz: net katmanda küçük parlak çekirdek alır
        self._d_near = np.argsort(-self.d_depth)[:config.CRYSTAL_DUST_CORES]
        # Ön plan bulanık kristaller
        f = config.CRYSTAL_FG_COUNT
        lo, hi = config.CRYSTAL_FG_SIZE
        self.f_size = rng.uniform(lo, hi, f).astype(np.float32) * s
        self.f_shape = np.zeros((f, 5, 2), np.float32)
        for i in range(f):
            pts = _shard(rng, 4 + (i % 2))
            self.f_shape[i, :len(pts)] = pts
            self.f_shape[i, len(pts):] = pts[0]
        self.f_nv = np.array([4 + (i % 2) for i in range(f)])
        self.f_pos = np.zeros((f, 2), np.float32)
        self.f_vel = np.zeros((f, 2), np.float32)
        self.f_drift = (rng.uniform(-1, 1, (f, 2)) * np.array([150.0, 90.0]) * s).astype(np.float32)
        self.f_angle = rng.uniform(0, TAU, f).astype(np.float32)
        self.f_spin = rng.uniform(-1.4, 1.4, f).astype(np.float32)
        # Palet
        self.theme_index = int(config.CRYSTAL_THEME_DEFAULT)
        n_all = n + config.CRYSTAL_DUST_COUNT + config.CRYSTAL_FG_COUNT
        self.tornado = False
        self._tb = 0.0
        self._anchor = np.zeros(2, np.float32)
        self._t_h = rng.uniform(0, 1, n_all).astype(np.float32)
        self._t_th = rng.uniform(0, TAU, n_all).astype(np.float32)
        self._t_rj = rng.uniform(0.8, 1.15, n_all).astype(np.float32)
        self._t_w = rng.uniform(0.9, 1.1, n_all).astype(np.float32)
        self._t_rise = rng.uniform(0.8, 1.2, n_all).astype(np.float32)
        self._t_start = np.zeros((n_all, 2), np.float32)
        self._t_prev = np.zeros((n_all, 2), np.float32)
        self._t_vel = np.zeros((n_all, 2), np.float32)
        self._t_kick = 0.0
        self._t_bass = 0.0
        self._z = np.zeros(n_all, np.float32)
        self._vscale = np.ones(n_all, np.float32)  # boyut çarpanı (derinlik): [kristal | toz | ön plan]
        self._vbright = np.ones(n_all, np.float32)  # parlaklık çarpanı (derinlik)
        self._t_rj[n:n + config.CRYSTAL_DUST_COUNT] = rng.uniform(0.97, 1.07, config.CRYSTAL_DUST_COUNT)  # toz huni çeperinde
        self._topP = np.zeros(2, np.float32)
        self._lagB = np.zeros(2, np.float32)
        self._len = float(config.ORB_VORTEX_HEIGHT)
        self._dirv = np.array([0.0, -1.0], np.float32)
        self._bend = np.zeros(2, np.float32)
        self._rib_phase = 0.0
        self._layer_buf = None  # tam çözünürlük katmanı için yeniden kullanılan tampon
        self._coarse = False  # ışıma katmanı 1/6 ölçekte mi (yalnızca uzun köprü)
        self._bridge = 0.0   # 0 = genişleyen huni, 1 = genişleyip daralan köprü
        self._two = 0.0      # iki el kilidi (0..1, yumuşak)
        self._boost = 0.0
        self._pulse = 1.0
        self._wave_t = None
        self._vfront = np.ones(n_all, bool)
        self.lively = False  # BEAT stili: mid/treble tepkisi daha canlı
        self._pal = self._theme_target()
        self.active = False
        self.gathering = False
        self.gather_done = False
        self._gather_t = 0.0
        self._gather_to = (0.0, 0.0)
        self._launch = 0.0
        self._dlaunch = 0.0
        self._cool = 0.0
        self._time = 0.0

    # ---- Tema ----

    def _theme_target(self):
        return np.array(config.CRYSTAL_THEMES[self.theme_index][1:5], np.float32)

    @property
    def theme_name(self):
        return config.CRYSTAL_THEMES[self.theme_index][0]

    def cycle_theme(self):
        self.theme_index = (self.theme_index + 1) % len(config.CRYSTAL_THEMES)
        return self.theme_name

    @property
    def light_color(self):
        """Çevre aydınlatmasının rengi: yumuşatılmış paletten (BGR)."""
        p = self._pal
        return tuple(float(v) for v in 0.6 * p[0] + 0.25 * p[1] + 0.15 * p[2])

    # ---- Yaşam döngüsü ----

    def clear(self):
        self.tornado = False
        self._vfront[:] = True
        self._z[:] = 0.0
        self._vscale[:] = 1.0
        self._vbright[:] = 1.0
        self.active = self.gathering = self.gather_done = False
        self._launch = self._dlaunch = self._cool = 0.0

    def burst(self, origin, color=None):
        """Topun merkezinden radyal patlama; toz ve ön plan parçaları aynı hız alanıyla savrulur."""
        lo, hi = config.ORB_CRYSTAL_BURST_SPEED
        o = np.asarray(origin, np.float32)
        s = config.UI_SCALE
        theta = self._rng.uniform(0, TAU, self.n)
        speed = self._rng.uniform(lo, hi, self.n) * s
        self.pos[:] = o + np.stack([np.cos(theta), np.sin(theta)], 1) * 6.0
        self.vel[:] = np.stack([np.cos(theta) * speed, np.sin(theta) * speed], 1)
        m = len(self.d_pos)
        td = self._rng.uniform(0, TAU, m)
        sd = self._rng.uniform(lo, hi, m) * s * (0.6 + 0.6 * self.d_depth)
        self.d_pos[:] = o
        self.d_vel[:] = np.stack([np.cos(td) * sd, np.sin(td) * sd], 1)
        tf = self._rng.uniform(0, TAU, len(self.f_pos))
        sf = self._rng.uniform(lo, hi, len(self.f_pos)) * s * 1.1
        self.f_pos[:] = o
        self.f_vel[:] = np.stack([np.cos(tf) * sf, np.sin(tf) * sf], 1)
        self.tornado = False
        self.active, self.gathering, self.gather_done = True, False, False
        self._launch = 0.35  # patlama sırasında yay çekimi zayıf: önce saçılır
        self._dlaunch = 0.6
        self._cool = 0.0

    def begin_gather(self, point):
        if self.active and not self.gathering:
            self.tornado = False
            self.gathering, self.gather_done, self._gather_t = True, False, 0.0
            self._gather_to = (float(point[0]), float(point[1]))

    @property
    def centroid(self):
        return (float(self.pos[:, 0].mean()), float(self.pos[:, 1].mean()))

    @property
    def spread(self):
        c = self.pos.mean(axis=0)
        return float(np.sqrt(((self.pos - c) ** 2).sum(1)).mean())

    # ---- Hortum ----

    def _all_pos(self):
        return np.concatenate([self.pos, self.d_pos, self.f_pos], 0)

    def _set_all_pos(self, p):
        n, m = self.n, len(self.d_pos)
        self.pos[:], self.d_pos[:], self.f_pos[:] = p[:n], p[n:n + m], p[n + m:]

    def begin_tornado(self, anchor):
        """Sürü -> hortum: mevcut kristal, toz ve ön plan parçaları kaybolmadan huni yörüngelerine çekilir."""
        if not self.active or self.gathering or self.tornado:
            return
        a = np.asarray(anchor, np.float32)
        allp = self._all_pos()
        d = allp - a
        self._t_th = np.arctan2(d[:, 1], d[:, 0]).astype(np.float32)
        self._t_start = allp.copy()
        self._t_prev = allp.copy()
        self._t_vel = np.concatenate([self.vel, self.d_vel, self.f_vel], 0).astype(np.float32)
        self._anchor = a.copy()
        self._lagB = a.copy()
        self._topP = a + np.array([0.0, -config.ORB_VORTEX_HEIGHT], np.float32)
        self._len = float(config.ORB_VORTEX_HEIGHT)
        self._dirv = np.array([0.0, -1.0], np.float32)
        self._bend[:] = 0.0
        self._bridge = self._two = 0.0
        self._boost, self._wave_t = 0.0, None
        self._tb, self.tornado = 0.0, True
        self._t_kick = 0.0

    def end_tornado(self):
        """Hortum -> serbest sürü: parçalar o anki teğetsel hızlarıyla dışa fırlar."""
        if not self.tornado:
            return
        self.tornado = False
        v = self._t_vel.copy()
        rad = self._all_pos() - self._anchor
        rad /= np.sqrt((rad ** 2).sum(1))[:, None] + 1e-3
        v += rad * config.ORB_VORTEX_FLING_RADIAL
        n, m = self.n, len(self.d_pos)
        self.vel[:], self.d_vel[:], self.f_vel[:] = v[:n], v[n:n + m], v[n + m:]
        self._launch, self._dlaunch, self._cool = 0.5, 0.6, 0.35

    @staticmethod
    def _smooth(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def _update_tornado(self, dt, target, frame_size, bass, new_beat, hand_vel=None, top=None):
        cfg = config
        if target is not None:
            self._anchor += (np.asarray(target, np.float32) - self._anchor) * (1.0 - math.exp(-dt / cfg.ORB_VORTEX_ANCHOR_TAU))
        # Eksen: tek elde dikey boy; iki elde başlatan el taban, diğer el hedef (boy ve eğim canlı)
        if top is not None:
            self._topP += (np.asarray(top, np.float32) - self._topP) * (1.0 - math.exp(-dt / cfg.ORB_VORTEX_ANCHOR_TAU))
            v = self._topP - self._anchor
            dist = float(np.hypot(*v))
            length_t = min(max(dist, cfg.ORB_VORTEX_LEN_MIN), cfg.ORB_VORTEX_LEN_MAX)
            dir_t = v / dist if dist > 1.0 else np.array([0.0, -1.0], np.float32)
            b_t = float(self._smooth((dist - cfg.ORB_VORTEX_BRIDGE_START)
                                     / (cfg.ORB_VORTEX_BRIDGE_FULL - cfg.ORB_VORTEX_BRIDGE_START)))
        else:
            length_t, dir_t = cfg.ORB_VORTEX_HEIGHT, np.array([0.0, -1.0], np.float32)
            b_t = 0.0
            # ikinci el çıkınca tepe noktası mevcut uçtan dikey konuma yumuşakça iner (sıçrama yok)
            self._topP[:] = self._anchor + self._dirv * self._len
        self._bridge += (b_t - self._bridge) * (1.0 - math.exp(-dt / cfg.ORB_VORTEX_BRIDGE_TAU))
        self._two += ((1.0 if top is not None else 0.0) - self._two) * (1.0 - math.exp(-dt / 0.10))
        ka = 1.0 - math.exp(-dt / (0.04 if top is not None else 0.08))
        self._len += (length_t - self._len) * ka
        self._dirv += (dir_t - self._dirv) * ka
        self._dirv /= float(np.hypot(*self._dirv)) + 1e-6
        # Tek el S-eğrisi: üst katmanlar tabana yay gecikmesiyle gelir
        self._lagB += (self._anchor - self._lagB) * (1.0 - math.exp(-dt / cfg.ORB_VORTEX_LAG_TAU))
        self._bend = (self._lagB - self._anchor) * cfg.ORB_VORTEX_BEND
        # Müzik: yeni bas vuruşu (beat_id değişimi, kare başına en çok bir kez) ->
        # tabandan tepeye parlama dalgası + anlık dönüş artışı
        if new_beat:
            self._t_kick = 1.0
            self._wave_t = 0.0
        self._t_kick *= math.exp(-dt / 0.15)
        if self._wave_t is not None:
            self._wave_t += dt
            if self._wave_t > cfg.ORB_VORTEX_WAVE_SECONDS + 0.2:
                self._wave_t = None
        speed = math.hypot(*hand_vel) if hand_vel is not None else 0.0
        if speed >= cfg.ORB_VORTEX_FAST_SPEED:
            self._boost = 1.0
        self._boost *= math.exp(-dt / cfg.ORB_VORTEX_BOOST_TAU)
        self._t_bass += (bass - self._t_bass) * (1.0 - math.exp(-dt / 0.08))
        pulse = 1.0 + cfg.ORB_VORTEX_BASS_RADIUS * self._t_bass + cfg.ORB_VORTEX_BEAT_KICK * self._t_kick
        self._pulse = pulse
        spin_k = 1.0 + cfg.ORB_VORTEX_SPIN_BOOST * self._boost + 0.6 * self._t_kick + 0.4 * self._t_bass
        h_old = self._t_h
        h = h_old + cfg.ORB_VORTEX_RISE * self._t_rise * dt
        wrapped = h >= 1.0
        h = h % 1.0
        bk = self._bridge
        prof = (1.0 - bk) * (1.0 - cfg.ORB_VORTEX_SPIN_DECAY * h) + bk * (1.0 - cfg.ORB_VORTEX_SPIN_DECAY * np.sin(np.pi * h))
        omega = cfg.ORB_VORTEX_SPIN * prof * self._t_w * spin_k
        self._rib_phase = (self._rib_phase + cfg.ORB_VORTEX_SPIN * 0.8 * spin_k * dt) % TAU
        th = self._t_th + omega * dt
        self._t_h, self._t_th = h.astype(np.float32), (th % TAU).astype(np.float32)
        r = self._vortex_radius(h) * self._t_rj * pulse
        z = np.sin(self._t_th)
        T = self._axis_points(h, r * np.cos(self._t_th), cfg.ORB_VORTEX_TILT_Y * r * z)
        self._tb = min(self._tb + dt / cfg.ORB_VORTEX_PULL_SECONDS, 1.0)
        e = float(self._smooth(self._tb))
        newp = self._t_start * (1.0 - e) + T * e
        w, hgt = frame_size
        newp[:, 0] = np.clip(newp[:, 0], 0, w)
        newp[:, 1] = np.clip(newp[:, 1], 0, hgt)
        vel = (newp - self._t_prev) / max(dt, 1e-3)
        vel = np.where(wrapped[:, None], self._t_vel, vel)  # h sarması ışınlanmadır: hız hesabına katılmaz
        self._t_vel = 0.6 * self._t_vel + 0.4 * vel
        self._t_prev = newp
        self._set_all_pos(newp)
        n, m = self.n, len(self.d_pos)
        self.vel[:], self.d_vel[:], self.f_vel[:] = self._t_vel[:n], self._t_vel[n:n + m], self._t_vel[n + m:]
        self.angle += self.spin * 2.0 * dt
        self.f_angle += self.f_spin * dt
        # Sahte 3B derinlik: z > 0 ön yüz büyük/parlak, z < 0 arka yüz küçük/soluk; h uçlarında yumuşak sönme
        (fs, fb), (bs, bb) = cfg.ORB_VORTEX_FRONT, cfg.ORB_VORTEX_BACK
        edge = self._smooth(h / 0.08) * self._smooth((1.0 - h) / 0.12)
        scale = ((fs + bs) * 0.5 + (fs - bs) * 0.5 * z) * (0.6 + 0.4 * edge)
        bright = ((fb + bb) * 0.5 + (fb - bb) * 0.5 * z) * (0.35 + 0.65 * edge)
        if self._wave_t is not None:  # tabandan tepeye yükselen parlama dalgası
            front = self._wave_t / cfg.ORB_VORTEX_WAVE_SECONDS
            bright = bright * (1.0 + cfg.ORB_VORTEX_WAVE_GAIN * np.exp(-((h - front) / 0.11) ** 2))
        self._z = z.astype(np.float32)
        self._vfront = z >= -0.05
        self._vscale = (1.0 + (scale - 1.0) * e).astype(np.float32)
        self._vbright = (1.0 + (bright - 1.0) * e).astype(np.float32)

    def _vortex_radius(self, h):
        """Hortum yarıçap profili: genişleyen koni ile genişleyip daralan köprünün `bridge` ile karışımı."""
        cfg = config
        h = np.asarray(h, np.float32)
        r_cone = cfg.ORB_VORTEX_R_BOT + (cfg.ORB_VORTEX_R_TOP - cfg.ORB_VORTEX_R_BOT) * (h ** cfg.ORB_VORTEX_EXPONENT)
        if self._bridge < 1e-3:
            return r_cone
        r_bridge = cfg.ORB_VORTEX_R_BOT + (cfg.ORB_VORTEX_BRIDGE_R_MID - cfg.ORB_VORTEX_R_BOT) * (np.sin(np.pi * h) ** 0.85)
        return (1.0 - self._bridge) * r_cone + self._bridge * r_bridge

    def _end_point(self):
        """Hortumun tepe noktası (iki elde bükülme sıfır: tam hedef avuçta)."""
        return self._anchor + self._dirv * self._len + self._bend * (1.0 - self._two)

    def _axis_points(self, h, off, dy, with_bend=True):
        """Eksen üzerindeki h noktasından yan (off) ve derinlik (dy) kaymasıyla ekran konumları.
        Derinlik kayması eksen boyunca uygulanır (d=[0,-1] iken eski davranışla aynı)."""
        d = self._dirv
        perp = np.array([-d[1], d[0]], np.float32)
        c = self._anchor[None, :] + d[None, :] * (self._len * h)[:, None]
        if with_bend:
            env = (1.0 - self._two) * h ** 1.5 + self._two * 0.35 * np.sin(np.pi * h)
            c = c + self._bend[None, :] * env[:, None]
        p = c + perp[None, :] * off[:, None]
        p += (-d)[None, :] * np.asarray(dy, np.float32)[:, None]
        return p.astype(np.float32)

    # ---- Fizik ----

    def _update_extras(self, dt, anchor, frame_size, gather):
        """Bokeh tozu ve ön plan parçaları: sürünün hareketini gecikmeyle izler."""
        w, h = frame_size
        s = config.UI_SCALE
        mean_v = self.vel.mean(axis=0)
        anchor = np.asarray(anchor, np.float32)
        if gather:
            self.d_pos += (anchor - self.d_pos) * (1.0 - math.exp(-dt / 0.10))
            self.f_pos += (anchor - self.f_pos) * (1.0 - math.exp(-dt / 0.12))
            self.f_angle += self.f_spin * dt
            return
        self._dlaunch = max(self._dlaunch - dt, 0.0)
        wob = 0.65 + 0.35 * np.sin(self._time * 0.9 + self.d_phase)
        target = anchor + self.d_off * wob[:, None]
        k = 7.0 * (0.12 if self._dlaunch > 0.0 else 1.0)
        acc = (target - self.d_pos) * k + mean_v * (0.9 * self.d_depth)[:, None]
        acc += self._rng.normal(0.0, 70.0 * s, self.d_pos.shape).astype(np.float32)
        self.d_vel += acc * dt
        self.d_vel *= math.exp(-2.2 * dt)
        self.d_pos += self.d_vel * dt
        np.clip(self.d_pos[:, 0], 0, w, out=self.d_pos[:, 0])
        np.clip(self.d_pos[:, 1], 0, h, out=self.d_pos[:, 1])
        # Ön plan: kameraya yakın, daha hızlı süzülür (paralaks)
        self.f_vel += (mean_v * 1.5 + self.f_drift - self.f_vel) * (1.0 - math.exp(-1.6 * dt))
        self.f_pos += self.f_vel * dt
        self.f_angle += self.f_spin * dt
        # Paralaks zarfı: ön plan parçaları sürü merkezinden CRYSTAL_FG_TETHER'den fazla
        # uzaklaşırsa yumuşak yayla geri çekilir; çizim ROI'si kompakt kalır.
        tether = config.CRYSTAL_FG_TETHER * s
        off = self.f_pos - anchor
        dist = np.sqrt((off ** 2).sum(1)) + 1e-3
        out = dist > tether
        if out.any():
            unit = off[out] / dist[out][:, None]
            excess = (dist[out] - tether)[:, None]
            self.f_vel[out] -= unit * excess * (12.0 * dt)
            radial = (self.f_vel[out] * unit).sum(1, keepdims=True)
            self.f_vel[out] -= unit * np.maximum(radial, 0.0) * (1.0 - math.exp(-6.0 * dt))
            self.f_drift[out] -= unit * np.maximum((self.f_drift[out] * unit).sum(1, keepdims=True), 0.0)
            hard = tether * 1.25  # sert sınır: ROI hiçbir koşulda zarfın çok dışına taşmaz
            self.f_pos[out] = anchor + unit * np.minimum(dist[out], hard)[:, None]
        for axis, limit in ((0, w), (1, h)):
            low, high = self.f_pos[:, axis] < 0, self.f_pos[:, axis] > limit
            self.f_vel[low, axis] = np.abs(self.f_vel[low, axis])
            self.f_vel[high, axis] = -np.abs(self.f_vel[high, axis])
            self.f_drift[low, axis] = np.abs(self.f_drift[low, axis])
            self.f_drift[high, axis] = -np.abs(self.f_drift[high, axis])
            np.clip(self.f_pos[:, axis], 0, limit, out=self.f_pos[:, axis])

    def update(self, dt, target, hand_vel, frame_size, bass=0.0, new_beat=False, gather_point=None, top_point=None):
        """target: elin yönlendirme noktası (None: el yok). hand_vel: (vx, vy) px/sn.

        new_beat: bu adımda yeni bir bas vuruşu var mı (LightOrbSystem beat_id değişiminden
        üretir; aynı vuruş için yalnızca bir kez True gelir).
        """
        if not self.active:
            return
        dt = min(max(dt, 0.0), 0.1)
        self._time += dt
        self._pal += (self._theme_target() - self._pal) * (1.0 - math.exp(-config.CRYSTAL_THEME_EMA * dt))
        if self.tornado and not self.gathering:
            self._update_tornado(dt, target, frame_size, bass, new_beat, hand_vel, top_point)
            return
        relax = 1.0 - math.exp(-dt / 0.1)
        self._vfront[:] = True
        self._z[:] = 0.0
        self._vscale += (1.0 - self._vscale) * relax  # hortumdan çıkınca derinlik ölçeği yumuşakça sönümlenir
        self._vbright += (1.0 - self._vbright) * relax
        if self.gathering:
            if gather_point is not None:
                self._gather_to = (float(gather_point[0]), float(gather_point[1]))
            self._gather_t += dt
            goal = np.asarray(self._gather_to, np.float32)
            tau = 0.09
            step = 1.0 - math.exp(-dt / tau)
            delta = goal - self.pos
            self.vel[:] = delta / tau * 0.5
            self.pos += delta * step
            self.angle += self.spin * dt
            self._update_extras(dt, goal, frame_size, True)
            if self._gather_t >= config.ORB_CRYSTAL_GATHER_SECONDS:
                self.gather_done = True
            return

        s = config.UI_SCALE
        speed = math.hypot(*hand_vel) if hand_vel is not None else 0.0
        acc = np.zeros_like(self.pos)
        if target is not None:
            self.orbit_phase += self.orbit_w * dt
            wobble = 1.0 + 0.18 * np.sin(self._time * 3.1 + self.orbit_r)
            ring = np.stack([np.cos(self.orbit_phase), np.sin(self.orbit_phase)], 1)
            desired = np.asarray(target, np.float32) + ring * (self.orbit_r * wobble)[:, None]
            follow = config.ORB_CRYSTAL_FOLLOW * (0.12 if self._launch > 0.0 else 1.0)
            acc += (desired - self.pos) * follow
            acc += np.asarray(hand_vel, np.float32) * config.ORB_CRYSTAL_PUSH
            if speed >= config.ORB_CRYSTAL_SWIPE_SPEED and self._cool <= 0.0:
                kick = self._rng.uniform(0.75, 1.15, self.n).astype(np.float32)
                self.vel += np.asarray(hand_vel, np.float32) * kick[:, None] * 0.9
                self._launch, self._cool = 0.5, 0.35
            damping = 1.3 if self._launch > 0.0 else 6.5
        else:
            sway = np.stack([np.sin(self._time * 0.9 + self.orbit_phase),
                             np.cos(self._time * 0.7 + self.orbit_r)], 1) * 14.0 * s
            acc += sway  # havada asılı hafif salınım
            damping = 1.6  # düşük sürtünme: süzülüp yavaşça durur
        self._launch = max(self._launch - dt, 0.0)
        self._cool = max(self._cool - dt, 0.0)

        # Ayrışma: yakın kristaller birbirini iter (22x22, vektörel).
        sep = config.ORB_CRYSTAL_SEPARATION
        diff = self.pos[:, None, :] - self.pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1)) + 1e-3
        push = np.clip(1.0 - dist / sep, 0.0, None)
        np.fill_diagonal(push, 0.0)
        acc += (diff / dist[..., None] * push[..., None]).sum(1) * 900.0 * s

        center = self.pos.mean(axis=0)
        if new_beat:  # yeni bas vuruşu: hafif dışa titreşim
            out = self.pos - center
            norm = np.sqrt((out ** 2).sum(1))[:, None] + 1e-3
            self.vel += out / norm * 140.0 * s

        self.vel += acc * dt
        self.vel *= math.exp(-damping * dt)
        v = np.sqrt((self.vel ** 2).sum(1))
        over = np.maximum(v / config.ORB_CRYSTAL_MAX_SPEED, 1.0)[:, None]
        self.vel /= over
        self.pos += self.vel * dt
        # Kenarlardan elastik sekme
        w, h = frame_size
        for axis in (0, 1):
            lo, hi = self.size, (w if axis == 0 else h) - self.size
            under, above = self.pos[:, axis] < lo, self.pos[:, axis] > hi
            self.pos[under, axis] = 2 * lo[under] - self.pos[under, axis]
            self.vel[under, axis] = np.abs(self.vel[under, axis])
            self.pos[above, axis] = 2 * hi[above] - self.pos[above, axis]
            self.vel[above, axis] = -np.abs(self.vel[above, axis])
            self.pos[:, axis] = np.clip(self.pos[:, axis], lo, hi)
        self.angle += self.spin * (1.0 + np.minimum(v / 600.0, 3.0)) * dt
        self._update_extras(dt, self.pos.mean(axis=0), frame_size, False)

    def _draw_ribbons(self, small, offs, scale, gain, P, S, A):
        """Aktif temanın primary/secondary renkleriyle aşağıdan yukarı dönen sarmal şeritler ve taban halkası
        (1/4 ölçekli katmanda; mevcut tek GaussianBlur yumuşatır)."""
        cfg = config
        K, M = cfg.ORB_VORTEX_RIBBONS, (22 if scale <= 4 else 16)
        h = np.linspace(0.02, 0.98, M + 1).astype(np.float32)
        r = self._vortex_radius(h) * self._pulse
        ph = self._rib_phase + np.arange(K, dtype=np.float32)[:, None] * (TAU / K)
        th = ph + cfg.ORB_VORTEX_RIBBON_TWIST * h[None, :]            # (K, M+1)
        z = np.sin(th)
        off = (r[None, :] * np.cos(th)).reshape(-1)
        dy = (cfg.ORB_VORTEX_TILT_Y * r[None, :] * z).reshape(-1)
        pts = self._axis_points(np.tile(h, K), off, dy).reshape(K, M + 1, 2)
        p8 = np.round((pts - offs) / scale * 8.0).astype(np.int32)
        segs = np.stack([p8[:, :-1], p8[:, 1:]], 2).reshape(-1, 2, 2)
        kk = np.repeat(np.arange(K), M)
        zm = ((z[:, :-1] + z[:, 1:]) * 0.5).reshape(-1)
        boost = 1.0 + (0.8 if self._wave_t is not None else 0.0)
        for ci, col in ((0, P), (1, S)):
            for front, dim in ((False, 0.5), (True, 1.0)):
                sel = (kk % 2 == ci) & ((zm >= 0) == front)
                if sel.any():
                    cv2.polylines(small, list(segs[sel]), False,
                                  np.clip(col * gain * dim * boost * 1.1, 0, 255).tolist(), 1, cv2.LINE_AA, 3)
        # Taban: küçük dönen halka (3 yay)
        rr = cfg.ORB_VORTEX_R_BOT * cfg.ORB_VORTEX_RING_RADIUS * self._pulse / scale
        ax = (max(int(rr), 2), max(int(rr * cfg.ORB_VORTEX_TILT_Y * 2.5), 1))
        a0 = math.degrees(self._rib_phase * 1.3)
        rot = math.degrees(math.atan2(float(self._dirv[0]), -float(self._dirv[1])))  # halka eksene dik
        rings = [(self._anchor, 1.0, 1.0)]
        if self._bridge > 0.2:  # hedef avuçta sönümlenen eşleşik karşılama halkası (ters yönde döner)
            rings.append((self._end_point(), self._bridge, -1.0))
        for pt, k_ring, sgn in rings:
            c = ((pt - offs) / scale).astype(np.int32)
            for j, col in enumerate((P, S, A)):
                aa = sgn * a0 + 120 * j
                cv2.ellipse(small, (int(c[0]), int(c[1])), ax, rot, aa, aa + 80,
                            np.clip(col * gain * 1.2 * k_ring, 0, 255).tolist(), 1, cv2.LINE_AA)

    # ---- Çizim ----

    def _draw_dust_cores(self, layer, offs, dust_cols, d_sc, d_br):
        """Kameraya en yakın birkaç toza net katmanda küçük parlak çekirdek ekler.

        Sürü merkezine yakın çekirdekler söner: tozlar merkezde toplandığında (toplanma, patlama
        başı) çekirdekler üst üste binip beyaz bir leke oluşturmaz.
        """
        near = self._d_near
        if len(near) == 0:
            return
        s = config.UI_SCALE
        pos = self.d_pos[near]
        center = self.pos.mean(axis=0)
        dist = np.sqrt(((pos - center) ** 2).sum(1))
        fade = self._smooth((dist - 18.0 * s) / (70.0 * s)) * self.d_depth[near] * d_br[near]
        cols = np.clip(dust_cols[self.d_col[near]] * (config.CRYSTAL_DUST_CORE_GAIN * fade)[:, None], 0, 255)
        p8 = np.round((pos - offs) * 8.0).astype(np.int32).tolist()
        rad = np.maximum(np.round(self.d_size[near] * d_sc[near] * 0.55 * 8.0), 8).astype(np.int32).tolist()
        cols = cols.tolist()
        for i in range(len(near)):
            if fade[i] > 0.03:
                cv2.circle(layer, tuple(p8[i]), rad[i], cols[i], -1, cv2.LINE_AA, 3)

    def draw(self, frame, color=None, k=1.0, audio=None):
        """Üç katmanlı holografik cam çizimi. `color` yalnızca eski imza uyumu içindir (palet temadan gelir)."""
        if not self.active or k < 0.02:
            return
        bass = audio.bass if (audio is not None and audio.available) else 0.0
        beat = 0.45 if (audio is not None and audio.available and audio.beat) else 0.0
        live = audio is not None and audio.available
        mid = audio.mid if live else 0.0
        treb = audio.treble if live else 0.0
        lively = 1.5 if self.lively else 1.0
        hue = config.AUDIO_CRYSTAL_SHIFT * mid * lively  # mid: fasetler arası renk kayması
        gain = min(k * (1.0 + 0.8 * bass + beat), 1.6)
        spec_gain = min(k * (1.0 + 1.1 * bass + 1.2 * beat + config.AUDIO_CRYSTAL_GLINT * treb * lively), 2.0)
        chroma = config.CRYSTAL_CHROMA_PX * config.UI_SCALE * (1.0 + 1.2 * bass + beat)
        radius_k = 1.0 + 0.5 * bass + beat * 0.4
        height, width = frame.shape[:2]
        pal = self._pal
        P, S, A, SP = pal[0], pal[1], pal[2], pal[3]
        nn, mm = self.n, len(self.d_pos)
        c_sc, d_sc, f_sc = self._vscale[:nn], self._vscale[nn:nn + mm], self._vscale[nn + mm:]
        c_br, d_br, f_br = self._vbright[:nn], self._vbright[nn:nn + mm], self._vbright[nn + mm:]

        # --- ROI: sürü + toz + ön plan ---
        glow_r = float(self.size.max()) * config.ORB_CRYSTAL_GLOW * radius_k
        margin = glow_r * 1.6 + 8
        if self.tornado:  # sarmal şeritler çeperde: yarıçap kadar ek pay
            margin = max(margin, max(config.ORB_VORTEX_R_TOP, config.ORB_VORTEX_BRIDGE_R_MID * self._bridge) * self._pulse + 10)
        fm = float(self.f_size.max()) * 1.4 + 8
        allp = np.concatenate([self.pos, self.d_pos, self.f_pos] + ([self._anchor[None, :], self._end_point()[None, :]] if self.tornado else []), 0)
        mn, mx = allp.min(axis=0), allp.max(axis=0)
        x1 = max(int(min(mn[0] - margin, self.pos[:, 0].min() - margin, self.f_pos[:, 0].min() - fm)), 0)
        y1 = max(int(min(mn[1] - margin, self.pos[:, 1].min() - margin, self.f_pos[:, 1].min() - fm)), 0)
        x2 = min(int(max(mx[0] + margin, self.f_pos[:, 0].max() + fm)) + 1, width)
        y2 = min(int(max(mx[1] + margin, self.f_pos[:, 1].max() + fm)) + 1, height)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return
        ox, oy = float(x1), float(y1)
        roi = frame[y1:y2, x1:x2]

        # --- Katman 1 (1/4 ölçek): parlama + arka plan bokeh tozu + ön plan bulanık kristaller ---
        # Uzun köprüde ROI büyür: katman 1/6'ya iner. Histerezis eşikte gidip gelmeyi (titremeyi) önler.
        self._coarse = self.tornado and self._bridge > (0.3 if self._coarse else 0.6)
        scale = 6 if self._coarse else 4
        sw, sh = (x2 - x1) // scale + 1, (y2 - y1) // scale + 1
        small = np.zeros((sh, sw, 3), np.uint8)
        offs = np.array([ox, oy], np.float32)
        glow_tones = np.stack([0.55 * P + 0.45 * 255.0, S, 0.7 * A + 0.3 * 255.0], 0) * (gain * 0.26)
        gt = (glow_tones[self.tint] * c_br[:, None]).tolist()
        q = ((self.pos - offs) / scale).astype(np.int32).tolist()
        rads = np.maximum(2, (self.size * c_sc * config.ORB_CRYSTAL_GLOW * radius_k / scale)).astype(np.int32).tolist()
        for i in range(self.n):
            cv2.circle(small, tuple(q[i]), rads[i], gt[i], -1)
        dust_cols = np.stack([P, S, A, SP], 0) * (gain * 1.3)
        dq = ((self.d_pos - offs) / scale).astype(np.int32).tolist()
        # 1/4 ölçekte yarıçap: eski /2.4 bölücüsü çoğu tozu 1 px'e indirip blur'da kaybediyordu
        d_rad = self.d_size * d_sc * (1.0 + 0.5 * bass) / config.CRYSTAL_DUST_DIVISOR * (4.0 / scale)
        dr = np.maximum(1, np.round(d_rad)).astype(np.int32)
        # Küçük noktalar blur'da enerjisini yayıp silikleşir: yarıçapı küçük olan daha parlak çizilir
        # (blur maliyeti aynı kalır). Kazanç sınırlı tutulur, üst üste binen tozlar beyaza patlamasın.
        boost = np.clip(config.CRYSTAL_DUST_BOOST / (dr + 0.6), 1.0, config.CRYSTAL_DUST_BOOST)
        dust_rgb = dust_cols[self.d_col] * (d_br * boost)[:, None]
        dc = np.clip(dust_rgb, 0, 255).tolist()
        dr = dr.tolist()
        for i in range(len(dq)):
            cv2.circle(small, tuple(dq[i]), dr[i], dc[i], -1)
        # Ön plan: dolgu + zıt yönlü iki renkli kenar (1/4 ölçekte 1 px = 4 px kayma)
        ca, sa = np.cos(self.f_angle), np.sin(self.f_angle)
        fx = self.f_shape[..., 0] * (self.f_size * f_sc)[:, None]
        fy = self.f_shape[..., 1] * (self.f_size * f_sc)[:, None]
        fwx = self.f_pos[:, 0:1] + fx * ca[:, None] - fy * sa[:, None]
        fwy = self.f_pos[:, 1:2] + fx * sa[:, None] + fy * ca[:, None]
        fpts = np.round((np.stack([fwx, fwy], -1) - offs) / scale * 8.0).astype(np.int32)
        fill_a, fill_b = (0.45 * gain * (0.6 * P + 0.4 * S)).tolist(), (0.45 * gain * (0.6 * S + 0.4 * A)).tolist()
        for i in range(len(fpts)):
            poly = fpts[i, :int(self.f_nv[i])]
            b = float(f_br[i])
            cv2.fillConvexPoly(small, poly, [v * b for v in (fill_a if i % 2 == 0 else fill_b)], cv2.LINE_AA, 3)
            cv2.polylines(small, [poly + 8], True, (P * gain * 0.9 * b).tolist(), 1, cv2.LINE_AA, 3)
            cv2.polylines(small, [poly - 8], True, (S * gain * 0.9 * b).tolist(), 1, cv2.LINE_AA, 3)
        if self.tornado and config.ORB_VORTEX_RIBBONS > 0:
            self._draw_ribbons(small, offs, scale, gain, P, S, A)
        small = cv2.GaussianBlur(small, (7, 7), 1.6)
        lw, lh = x2 - x1, y2 - y1
        buf = self._layer_buf
        if buf is None or buf.shape[0] < lh or buf.shape[1] < lw:  # yalnızca büyür: kare başına ayırma yok
            old_h, old_w = buf.shape[:2] if buf is not None else (360, 640)
            buf = self._layer_buf = np.empty((max(lh, old_h), max(lw, old_w), 3), np.uint8)
        layer = cv2.resize(small, (lw, lh), dst=buf[:lh, :lw], interpolation=cv2.INTER_LINEAR)
        self._draw_dust_cores(layer, offs, dust_cols, d_sc, d_br)

        # --- Katman 2 (tam çözünürlük): net kırık cam parçaları ---
        ca, sa = np.cos(self.angle), np.sin(self.angle)
        sx = self.shape[..., 0] * (self.size * c_sc)[:, None]
        sy = self.shape[..., 1] * (self.size * c_sc)[:, None]
        wx = self.pos[:, 0:1] + sx * ca[:, None] - sy * sa[:, None] - ox
        wy = self.pos[:, 1:2] + sx * sa[:, None] + sy * ca[:, None] - oy
        world = np.stack([wx, wy], -1)                      # (n, 6, 2)
        w8 = np.round(world * 8.0).astype(np.int32)        # 3 bit kesirli (alt piksel) koordinat
        # Faset renkleri: dönüş açısına göre primary <-> secondary <-> accent karışımı ve parlaklık
        ang = self.angle[self._fac_owner]
        ph = self._fac_phase
        t = (0.5 + 0.5 * np.cos(ang + ph[:, 0] + hue))[:, None]
        u = (0.5 + 0.5 * np.sin(ang * 1.7 + ph[:, 1] + hue))[:, None]
        bright = (0.35 + 0.6 * (0.5 + 0.5 * np.cos(ang * 2.0 + ph[:, 2])))[:, None]
        fcol = ((P * (1 - t) + S * t) * (1 - 0.5 * u) + A * (0.5 * u)) * (bright * gain * config.CRYSTAL_FACET_GAIN * c_br[self._fac_owner][:, None])
        fcol = np.clip(fcol, 0, 255).tolist()
        for f in np.argsort(self._z[:nn][self._fac_owner], kind="stable").tolist():  # arka yüz önce, ön yüz üstte
            i = self._fac_owner[f]
            cv2.fillConvexPoly(layer, w8[i][self._fac_idx[f]], fcol[f], cv2.LINE_AA, 3)
        # Kromatik kenar: zıt yönlere kaydırılmış primary / secondary konturlar
        cp = chroma * 8.0
        dirs = np.stack([np.cos(self.angle * 0.5 + self._chroma_phase),
                         np.sin(self.angle * 0.5 + self._chroma_phase)], 1)
        off8 = np.round(dirs * cp).astype(np.int32)
        nv = self.nv
        front = self._vfront[:nn]
        for grp, dim in ((~front, 0.62), (front, 1.0)):  # arka yüzdekiler soluk, ön yüzdekiler tam parlak
            ids = np.nonzero(grp)[0].tolist()
            if not ids:
                continue
            prim = [w8[i, :nv[i]] + off8[i] for i in ids]
            sec = [w8[i, :nv[i]] - off8[i] for i in ids]
            cv2.polylines(layer, sec, True, np.clip(S * gain * dim, 0, 255).tolist(), 1, cv2.LINE_AA, 3)
            cv2.polylines(layer, prim, True, np.clip(P * gain * dim, 0, 255).tolist(), 1, cv2.LINE_AA, 3)
        # Işığa bakan kenarlar: parlak beyaz specular çizgi
        nxt = np.roll(world, -1, axis=1)
        d = nxt - world
        ln = np.sqrt((d ** 2).sum(-1)) + 1e-6
        nrm = np.stack([d[..., 1], -d[..., 0]], -1) / ln[..., None]
        mid_pt = (world + nxt) * 0.5 - (self.pos - offs)[:, None, :]
        nrm = np.where(((mid_pt * nrm).sum(-1) < 0)[..., None], -nrm, nrm)
        facing = ((nrm @ _LIGHT_DIR) > 0.5) & (ln > 2.0)
        w8n = np.roll(w8, -1, axis=1)
        for grp, dim in ((~front, 0.62), (front, 1.0)):
            a_idx, b_idx = np.nonzero(facing & grp[:, None])
            if len(a_idx):
                segs = np.stack([w8[a_idx, b_idx], w8n[a_idx, b_idx]], 1)
                cv2.polylines(layer, list(segs), False, np.clip(SP * spec_gain * dim, 0, 255).tolist(), 1, cv2.LINE_AA, 3)
        spec_c = np.clip(SP * spec_gain, 0, 255).tolist()
        # Açıya bağlı mikro iç parıltı (glint): bas vuruşunda daha sık
        thr = 0.9 - 0.2 * min(bass + beat + treb * lively, 1.0)
        glint = np.cos(self.angle * 3.0 + self._glint_phase)
        for i in np.nonzero(glint > thr)[0]:
            gx, gy = w8[i, self._glint_vertex[i]]
            arm = int((3.0 + 5.0 * (glint[i] - thr) / (1.0 - thr + 1e-6) * spec_gain) * 8)
            cv2.line(layer, (gx - arm, gy), (gx + arm, gy), spec_c, 1, cv2.LINE_AA, 3)
            cv2.line(layer, (gx, gy - arm), (gx, gy + arm), spec_c, 1, cv2.LINE_AA, 3)
        cv2.add(roi, layer, dst=roi)


class LightOrbSystem:
    """Işık topu: HELD (elde) -> FLYING (serbest) -> HELD (yakalanınca) fiziği ve çizimi.

    Eller HandState listesidir (hand_id, velocity, center, finger_count dolu olmalı).
    Çizim, önceden hesaplanmış radyal parlama sprite'larıyla uint8 ROI toplamasıdır.
    """

    def __init__(self):
        self.enabled = False
        self.state = OrbState.OFF
        self.pos = (0.0, 0.0)
        self.vel = (0.0, 0.0)
        self.holder = None  # tutan elin kimliği
        self.intensity = 0.0  # 0..1 yumuşak açılıp sönme; ışık ve çizim buna göre
        self.catches = 0
        self.throws = 0
        self._time = 0.0
        self._lost = 0.0
        self._open_time = 0.0
        self._blocked = {}  # el kimliği -> geri yakalama engelinin bittiği an
        self._trail = deque(maxlen=config.ORB_TRAIL_POINTS)
        self._ring = None  # [x, y, yaş]
        self._color = np.array(config.ORB_DEFAULT_COLOR, np.float32)
        core, glow = config.ORB_RADIUS, config.ORB_GLOW_RADIUS
        # Dış parlama: renkli, yumuşak düşüşlü; çekirdek: beyaz-sıcak, kenarı net küre
        self._glow = _bake_glow(
            glow,
            lambda d: 0.75 * np.exp(-(d / 0.38) ** 2) + 0.35 * np.exp(-(d / 0.8) ** 2) * (1.0 - d * d),
        )
        self._core = _bake_glow(core * 1.5, lambda d: np.exp(-(d * 1.5 / 1.1) ** 4))
        n = config.ORB_TRAIL_POINTS
        self._dots = [  # kuyruk noktaları küçük küreyle orantılı: eskiden yeniye 0.35 -> 1.0 çekirdek
            _bake_glow(core * (0.35 + 0.65 * k / max(n - 1, 1)) * 1.7,
                       lambda d: np.exp(-(d * 2.0) ** 2))
            for k in range(n)
        ]
        self._fist_time = 0.0
        self._open_held = 0.0  # tutan elin yumruk dışı kaldığı süre
        self._held_velocity = (0.0, 0.0)
        self._throw_ready = 0.0
        self._fist_grip = False  # yumrukla kilitli
        self.manual_grip = False  # L tuşuyla kilitli
        self._color_index = None  # C tuşu seçimi; None: seçili ışık rengi
        self._wait_release = False  # X sonrası açık el kapanana kadar yeniden doğma yok
        # Enerji portalı: HELD/FLYING üstünde bir biçim (PORTAL_HELD / PORTAL_FLYING)
        self.portal = False
        self._portal_k = 0.0  # 0 küçük top .. 1 tam portal (açılma/kapanma animasyonu)
        self._portal_charge = 0.0  # FIVE_SPLAYED sabit tutulma süresi
        self._portal_fist = 0.0
        self._sparks = []  # [x, y, vx, vy, yaş]
        self._rng = np.random.default_rng(7)
        self._portal_halo = _bake_glow(
            config.ORB_PORTAL_RADIUS * 1.3,
            lambda d: 0.55 * np.exp(-(d / 0.55) ** 2) + 0.30 * np.exp(-((d - 0.7) / 0.18) ** 2) * (1.0 - d * d),
        )
        self._halo_cache = {}
        # Kristal sürüsü: HELD üstünde VICTORY 0.35 sn -> SWARM; sürüde FIST 0.35 sn -> toplanıp HELD
        self.crystals = CrystalSwarm()
        self._victory_time = 0.0
        self._swarm_fist = 0.0
        self._vortex_time = 0.0
        self._vortex_hand = None
        self._gather_hand = None
        self._swarm_audio = (0.0, False)  # (bas, yeni vuruş): set_audio doldurur, update tüketir
        self._swarm_beat_id = None  # fiziğin gördüğü son beat_id
        self._audio_live = False
        self._audio_cool = 0.0
        self._audio_beat_id = None

    # ---- Durum ----

    @property
    def gripped(self):
        """HELD iken avuca kilitli mi (yumruk veya L tuşu)."""
        return self.state is OrbState.HELD and (self._fist_grip or self.manual_grip)

    def clear(self):
        """X: topu söndürür; el açılıp kapanmadan yeniden doğmaz."""
        self._to_off()
        self._wait_release = True

    def toggle_grip(self):
        """L: elde tutulan topu kilitler/çözer; top elde değilse bir şey yapmaz."""
        if self.state is OrbState.HELD:
            self.manual_grip = not self.manual_grip
            self._fist_grip = False
        return self.manual_grip

    def set_audio(self, audio, dt, lively=False):
        """M açıkken her güçlü bas vuruşunda (soğuma süreli) top/portal rengi ya da kristal teması ilerler.
        Sessizlikte hiçbir şey değişmez; C ile elle geçiş her zaman çalışır."""
        self.crystals.lively = lively
        self._audio_cool = max(self._audio_cool - max(dt, 0.0), 0.0)
        if audio is None or not audio.available:
            # M kapandı / ses yok: kristal fiziği aynı karede nötre döner.
            self._audio_live = False
            self._audio_beat_id = None
            self._swarm_beat_id = None
            self._swarm_audio = (0.0, False)
            return
        self._audio_live = True
        beat_id = audio.beat_id
        # Kristal/hortum fiziği: aynı karenin sesi update()'ten önce burada hazırlanır (draw'a
        # bağlı değil). Yeni vuruş yalnızca beat_id değişince üretilir ve update tüketene kadar
        # bekler; aynı beat_id ile tekrar tetiklenmez, SWARM <-> TORNADO geçişinde kaybolmaz.
        pending = self._swarm_audio[1]
        new_beat = self._swarm_beat_id is not None and beat_id != self._swarm_beat_id
        self._swarm_beat_id = beat_id
        self._swarm_audio = (float(audio.bass), bool(pending or new_beat))
        fresh = self._audio_beat_id is not None and beat_id != self._audio_beat_id
        self._audio_beat_id = beat_id
        if fresh and self.enabled and self._audio_cool <= 0.0 and self.state is not OrbState.OFF:
            self._audio_cool = config.AUDIO_ORB_COLOR_COOLDOWN
            self.cycle_color(from_nearest=True)

    def cycle_color(self, from_nearest=False):
        """C: top rengini (SWARM'da kristal prizma temasını) sıradakine geçirir."""
        if self.is_crystal:
            self.crystals.cycle_theme()
            return self.crystals.theme_index
        n = len(config.ORB_COLORS)
        if self._color_index is None and from_nearest:  # ses: mevcut renge en yakın palet renginden bir sonrakine
            pal = np.array(config.ORB_COLORS, np.float32)
            self._color_index = int(((pal - self._color) ** 2).sum(1).argmin())
        self._color_index = 0 if self._color_index is None else (self._color_index + 1) % n
        return self._color_index

    def set_enabled(self, enabled):
        self.enabled = enabled
        if not enabled:
            self._to_off()

    def toggle(self):
        self.set_enabled(not self.enabled)
        return self.enabled

    @property
    def is_portal(self):
        return self.portal and self.state is not OrbState.OFF

    @property
    def portal_charge(self):
        """0..1: FIVE_SPLAYED şarj ilerlemesi (halka 0.25 sn'de görünür); portal değilken."""
        if self.portal or self.state is not OrbState.HELD:
            return 0.0
        return min(self._portal_charge / config.ORB_PORTAL_HOLD_SECONDS, 1.0)

    def _to_off(self):
        self.portal = False
        self._portal_charge = self._portal_fist = 0.0
        self.state = OrbState.OFF
        self.holder = None
        self._open_time = 0.0
        self._ring = None
        self._blocked.clear()
        self._fist_grip = self.manual_grip = False
        self.crystals.clear()
        self._victory_time = self._swarm_fist = self._vortex_time = 0.0
        self._gather_hand = self._vortex_hand = None

    @property
    def is_swarm(self):
        return self.state is OrbState.SWARM

    @property
    def is_tornado(self):
        return self.state is OrbState.TORNADO

    @property
    def is_crystal(self):
        return self.state in (OrbState.SWARM, OrbState.TORNADO)

    @property
    def status(self):
        """HUD kapsülü yazısı (ASCII)."""
        if not self.enabled:
            return ""
        if self.gripped:
            return "ORB PASS: GRIPPED"
        if self.is_tornado:
            return "ORB PASS: CRYSTAL_TORNADO"
        if self.is_swarm:
            return "ORB PASS: CRYSTALS"
        if self.is_portal:
            return f"ORB PASS: PORTAL_{self.state.value}"
        return "ORB PASS" if self.state is OrbState.OFF else f"ORB PASS: {self.state.value}"

    @property
    def light_source(self):
        """Çevre aydınlatması için (x, y, (B, G, R), yoğunluk); top yoksa None."""
        if self.intensity < 0.02:
            return None
        if self.is_crystal:
            # Çevre ışığı kütle merkezini izler; yayılım arttıkça geniş çekirdeğe geçer.
            spread = min(self.crystals.spread / config.ORB_CRYSTAL_SPREAD_FULL, 1.0)
            return (self.pos[0], self.pos[1], self.crystals.light_color,
                    self.intensity * config.ORB_CRYSTAL_LIGHT, spread, 0.0)
        pulse = 0.0
        if self._portal_k > 0.0:
            pulse = (config.ORB_PORTAL_PULSE_DEPTH * self._portal_k
                     * math.sin(TAU * config.ORB_PORTAL_PULSE_HZ * self._time))
        return (self.pos[0], self.pos[1], tuple(float(c) for c in self._color), self.intensity,
                self._portal_k, pulse)

    def update(self, dt, control, hands, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT)):
        """Fiziği bir adım ilerletir. hands: algılanan tüm eller (en çok ORB_MAX_HANDS)."""
        dt = min(max(dt, 0.0), 0.1)
        self._time += dt
        # Mod ayrımı: aydınlatma durumu (FIST ile kapalı ışık dahil) topu etkilemez.
        if self._color_index is not None:
            chosen = config.ORB_COLORS[self._color_index]
        else:
            theme = theme_color(control)
            chosen = theme if theme is not None else config.ORB_DEFAULT_COLOR
        target = np.array(chosen, np.float32)
        tau = config.AUDIO_ORB_COLOR_SECONDS / 3.0 if self._audio_live else 0.125
        self._color += (target - self._color) * (1.0 - math.exp(-dt / tau))

        if self.enabled:
            if self.state is OrbState.OFF:
                self._try_spawn(dt, hands)
            elif self.state is OrbState.HELD:
                self._update_held(dt, hands)
            elif self.is_crystal:
                self._update_swarm(dt, hands, frame_size)
            else:
                self._update_flying(dt, hands, frame_size)
        # Yeni vuruş bu adımda tüketildi (sürü yoksa da atılır: sonradan geç tetiklenmesin).
        self._swarm_audio = (self._swarm_audio[0], False)
        self._update_portal(dt)
        goal = 1.0 if self.state is not OrbState.OFF else 0.0
        self.intensity += (goal - self.intensity) * (1.0 - math.exp(-config.ORB_FADE_HZ * dt))
        if self.state is not OrbState.OFF:
            self._trail.append(self.pos)
        elif self.intensity < 0.02:
            self._trail.clear()
        elif self._trail:
            self._trail.popleft()  # sönerken kuyruk kısalır
        if self._ring is not None:
            self._ring[2] += dt
            if self._ring[2] >= config.ORB_RING_SECONDS:
                self._ring = None

    def _update_portal(self, dt):
        """Açılma/kapanma animasyonu ve kıvılcımlar."""
        if self.portal:
            self._portal_k = min(self._portal_k + dt / config.ORB_PORTAL_OPEN_SECONDS, 1.0)
        else:
            self._portal_k = max(self._portal_k - dt / config.ORB_PORTAL_CLOSE_SECONDS, 0.0)
        if self._portal_k <= 0.0:
            self._sparks.clear()
            return
        radius = self._portal_radius()
        spin = 1.0 + min(math.hypot(*self.vel) / 900.0, 1.5)
        alive = []
        for spark in self._sparks:
            spark[4] += dt
            if spark[4] < config.ORB_PORTAL_SPARK_LIFE:
                spark[0] += spark[2] * dt
                spark[1] += spark[3] * dt
                alive.append(spark)
        self._sparks = alive
        if self.portal and self._portal_k > 0.3:
            # Çeperden teğet yönde savrulur; hedef sayıya yetişecek hızda doğar.
            want = config.ORB_PORTAL_SPARKS - len(self._sparks)
            for _ in range(max(0, min(want, int(config.ORB_PORTAL_SPARKS * dt / config.ORB_PORTAL_SPARK_LIFE) + 1))):
                angle = float(self._rng.uniform(0, TAU))
                rx, ry = math.cos(angle), math.sin(angle)
                tangent = float(self._rng.uniform(110, 200)) * config.UI_SCALE * spin
                outward = float(self._rng.uniform(15, 55)) * config.UI_SCALE
                self._sparks.append([
                    self.pos[0] + rx * radius * 0.88, self.pos[1] + ry * radius * 0.88,
                    -ry * tangent + rx * outward, rx * tangent + ry * outward, 0.0,
                ])

    def _portal_radius(self):
        t = self._portal_k
        e = t * t * (3.0 - 2.0 * t)
        return config.ORB_RADIUS + (config.ORB_PORTAL_RADIUS - config.ORB_RADIUS) * e

    def _try_spawn(self, dt, hands):
        opener = next((h for h in hands if h.hand_id is not None and h.pose in OPEN_POSES), None)
        if opener is None:
            self._open_time = 0.0
            self._wait_release = False
            return
        if self._wait_release:
            return
        self._open_time += dt
        if self._open_time >= config.ORB_SPAWN_HOLD:
            self._open_time = 0.0
            self.pos = opener.center
            self.vel = (0.0, 0.0)
            self.state, self.holder, self._lost = OrbState.HELD, opener.hand_id, 0.0
            self._reset_hold()
            self._trail.clear()
            self._ring = [self.pos[0], self.pos[1], 0.0]

    def _reset_hold(self):
        self._fist_time = self._open_held = 0.0
        self._held_velocity = (0.0, 0.0)
        self._fist_grip = self.manual_grip = False
        self._portal_charge = self._portal_fist = 0.0
        self._victory_time = 0.0
        self._throw_ready = self._time + config.ORB_CATCH_GRACE

    def _throw(self, velocity):
        """HELD -> FLYING: top elden verilen hız vektörüyle ayrılır, fırlatan ele engel konur."""
        speed = math.hypot(*velocity)
        scale = min(1.0, config.ORB_MAX_SPEED / max(speed, 1e-6))
        self.vel = (velocity[0] * scale, velocity[1] * scale)
        self.state = OrbState.FLYING
        if self.holder is not None:
            self._blocked[self.holder] = self._time + config.ORB_THROW_COOLDOWN_SEC
        self.holder = None
        self.throws += 1

    def _update_held(self, dt, hands):
        hand = next((h for h in hands if h.hand_id == self.holder), None)
        if hand is None:
            # Tutan kimlik kaybolduysa, topa yetişen başka bir el (yeniden bulunan el) devralır.
            hand = next((h for h in hands if h.hand_id is not None and
                         math.hypot(h.center[0] - self.pos[0], h.center[1] - self.pos[1])
                         <= config.ORB_CATCH_RADIUS), None)
            if hand is not None:
                self.holder = hand.hand_id
        if hand is None:
            # Hızlı savurmada hareket bulanıklığı eli kaybettirir: momentum korunur, top son hızla fırlar.
            if self.manual_grip:
                return  # L ile kilitli top el dönene kadar yerinde bekler
            if (math.hypot(*self._held_velocity) > config.ORB_LOSS_THROW_SPEED
                    and not self._fist_grip and self._time >= self._throw_ready):
                self._throw(self._held_velocity)
                return
            self._lost += dt
            if self._lost >= config.ORB_HAND_LOST_SECONDS:
                self.state, self.holder, self.vel = OrbState.FLYING, None, (0.0, 0.0)
            return
        self._lost = 0.0
        cx, cy = hand.center
        follow = 1.0 - math.exp(-config.ORB_FOLLOW_HZ * dt)
        self.pos = (self.pos[0] + (cx - self.pos[0]) * follow, self.pos[1] + (cy - self.pos[1]) * follow)
        self._held_velocity = hand.velocity
        self._update_portal_hold(dt, hand)
        if hand.pose is Gesture.VICTORY and not self.gripped:
            self._victory_time += dt
            if self._victory_time >= config.ORB_CRYSTAL_HOLD_SECONDS:
                self._start_swarm()
                return
        else:
            self._victory_time = 0.0
        # Kararlı yumruk topu avuca kilitler; kısa süreli kapanma (bulanıklık) sayılmaz.
        if self.portal:
            pass  # portal formunda yumruk kilitlemez, portalı kapatır (_update_portal_hold)
        elif hand.pose is Gesture.FIST:
            self._fist_time += dt
            self._open_held = 0.0
            if self._fist_time >= config.ORB_GRIP_FIST_SECONDS:
                self._fist_grip = True
        else:
            self._fist_time = 0.0
            self._open_held += dt
            if self._open_held >= config.ORB_GRIP_RELEASE_SECONDS:
                self._fist_grip = False
        if self.gripped:
            return  # kilitliyken hız ne olursa olsun fırlamaz
        if (math.hypot(*hand.velocity) >= config.ORB_THROW_SPEED_THRESHOLD
                and self._time >= self._throw_ready):
            self._throw(hand.velocity)  # avuç yan dönse, parmak sayısı düşse de hız yeter

    def _start_swarm(self):
        """HELD/PORTAL_HELD -> SWARM: topun merkezinden halka ve radyal kristal patlaması."""
        self.portal = False
        self._portal_k = 0.0
        self._sparks.clear()
        self._portal_charge = self._portal_fist = 0.0
        self.manual_grip = self._fist_grip = False
        self.crystals.burst(self.pos)
        self.state, self.holder, self.vel = OrbState.SWARM, None, (0.0, 0.0)
        self._swarm_fist = self._victory_time = 0.0
        self._gather_hand = None
        self._ring = [self.pos[0], self.pos[1], 0.0]

    @staticmethod
    def _guide(hands, holder=None):
        """Sürüyü yönlendiren nokta: INDEX ucu (uzanmışsa) yoksa avuç merkezi; el yoksa None."""
        if not hands:
            return None, (0.0, 0.0)
        hand = next((h for h in hands if h.hand_id == holder), hands[0]) if holder is not None else hands[0]
        reach = getattr(hand, "reach", None)
        if reach is not None and len(reach) and reach[0] > config.FINGER_OPEN_MARGIN:
            tip = hand.points[8]
            return (float(tip[0]), float(tip[1])), hand.velocity
        return hand.center, hand.velocity

    def _update_swarm(self, dt, hands, frame_size):
        crystals = self.crystals
        bass, new_beat = self._swarm_audio
        gather_point = None
        if crystals.gathering:
            hand = next((h for h in hands if h.hand_id == self._gather_hand), None)
            gather_point = hand.center if hand is not None else None
            crystals.update(dt, None, (0.0, 0.0), frame_size, bass, new_beat, gather_point)
            self.pos = crystals.centroid
            if crystals.gather_done:
                at = crystals._gather_to
                self.pos, self.vel = at, (0.0, 0.0)
                self.state, self.holder, self._lost = OrbState.HELD, self._gather_hand, 0.0
                self._reset_hold()
                crystals.clear()
                self._ring = [at[0], at[1], 0.0]
            return
        fist = next((h for h in hands if h.pose is Gesture.FIST and h.hand_id is not None), None)
        if self.is_tornado:
            self._update_tornado(dt, hands, frame_size, fist)
            return
        if fist is None:
            splay = next((h for h in hands if getattr(h, "is_five_splayed", False) and h.hand_id is not None), None)
            self._vortex_time = self._vortex_time + dt if splay is not None else 0.0
            if splay is not None and self._vortex_time >= config.ORB_VORTEX_HOLD_SECONDS:
                self._start_tornado(splay)
                return
        else:
            self._vortex_time = 0.0
        if fist is not None:
            self._swarm_fist += dt
            if self._swarm_fist >= config.ORB_CRYSTAL_GATHER_FIST_SECONDS:
                self._gather_hand = fist.hand_id
                crystals.begin_gather(fist.center)
                self._swarm_fist = 0.0
        else:
            self._swarm_fist = 0.0
        target, velocity = self._guide(hands)
        crystals.update(dt, target, velocity, frame_size, bass, new_beat)
        self.pos = crystals.centroid

    def _start_tornado(self, hand):
        """SWARM -> TORNADO: parçalar ~0.35 sn'de avucun üzerindeki huni yörüngelerine çekilir."""
        self.state = OrbState.TORNADO
        self._vortex_hand = hand.hand_id
        self._vortex_time = self._victory_time = self._swarm_fist = 0.0
        self.crystals.begin_tornado(hand.center)

    def _update_tornado(self, dt, hands, frame_size, fist):
        crystals = self.crystals
        bass, new_beat = self._swarm_audio
        if fist is not None:  # FIST 0.35 sn: mevcut toplanma yolu -> HELD
            self._swarm_fist += dt
            if self._swarm_fist >= config.ORB_CRYSTAL_GATHER_FIST_SECONDS:
                self._gather_hand = fist.hand_id
                crystals.begin_gather(fist.center)
                self._swarm_fist = 0.0
                self.state = OrbState.SWARM  # toplanma SWARM yolunda yürür (bitince HELD)
                self._vortex_hand = None
                return
        else:
            self._swarm_fist = 0.0
        # Taban = hortumu başlatan el (kimlikle); diğer el hedef. Başlatan kaybolursa kalan ele devir.
        hand = next((h for h in hands if h.hand_id is not None and h.hand_id == self._vortex_hand), None)
        if hand is None and hands:
            hand = hands[0]
            self._vortex_hand = hand.hand_id
        top = None
        if hand is not None:
            other = next((h for h in hands if h is not hand), None)
            if other is not None:
                top = other.center
        victory = next((h for h in hands if h.pose is Gesture.VICTORY and h.hand_id is not None), None)
        if victory is not None:  # VICTORY 0.35 sn: teğetsel hızlarla dışa fırla -> SWARM
            self._victory_time += dt
            if self._victory_time >= config.ORB_VORTEX_HOLD_SECONDS:
                crystals.end_tornado()
                self.state = OrbState.SWARM
                self._victory_time = self._vortex_time = 0.0
                self._vortex_hand = None
                self._ring = [self.pos[0], self.pos[1], 0.0]
                self.pos = crystals.centroid
                return
        else:
            self._victory_time = 0.0
        crystals.update(dt, hand.center if hand is not None else None,
                        hand.velocity if hand is not None else (0.0, 0.0), frame_size, bass, new_beat, None, top)
        self.pos = crystals.centroid

    def _update_portal_hold(self, dt, hand):
        """HELD: FIVE_SPLAYED + yavaş el 0.8 sn -> PORTAL; portalda 0.25 sn FIST -> küçük top."""
        slow = math.hypot(*hand.velocity) < config.ORB_PORTAL_MAX_SPEED
        if self.portal:
            if hand.pose is Gesture.FIST:
                self._portal_fist += dt
                if self._portal_fist >= config.ORB_PORTAL_FIST_SECONDS:
                    self.portal = False
                    self._portal_fist = 0.0
                    self._fist_time = config.ORB_GRIP_FIST_SECONDS  # HELD/GRIPPED'a döner
                    self._fist_grip = True
            else:
                self._portal_fist = 0.0
            return
        if (getattr(hand, "is_five_splayed", False) and slow and not self.gripped):
            self._portal_charge += dt
            if self._portal_charge >= config.ORB_PORTAL_HOLD_SECONDS:
                self.portal = True
                self._portal_charge = 0.0
                self._portal_fist = 0.0
        else:
            self._portal_charge = 0.0  # hızlanma veya bozulan poz: şarj sıfırlanır

    def _update_flying(self, dt, hands, frame_size):
        previous = self.pos
        x, y = previous[0] + self.vel[0] * dt, previous[1] + self.vel[1] * dt
        vx, vy = self.vel
        damping = config.ORB_DAMPING ** (dt * 30.0)
        vx, vy = vx * damping, vy * damping
        # Kenarlardan elastik sekme (top yarıçapı içeride kalır)
        r = self._portal_radius() * (0.8 if self.portal else 1.0)
        w, h = frame_size
        if x < r:
            x, vx = 2 * r - x, abs(vx)
        elif x > w - r:
            x, vx = 2 * (w - r) - x, -abs(vx)
        if y < r:
            y, vy = 2 * r - y, abs(vy)
        elif y > h - r:
            y, vy = 2 * (h - r) - y, -abs(vy)
        x, y = min(max(x, r), w - r), min(max(y, r), h - r)
        if math.hypot(vx, vy) < 6.0:
            vx = vy = 0.0
        self.pos, self.vel = (x, y), (vx, vy)

        best, best_gap = None, config.ORB_CATCH_RADIUS
        for hand in hands:
            if hand.hand_id is None or self._blocked.get(hand.hand_id, -1.0) > self._time:
                continue  # fırlatan elin geri yakalama engeli sürüyor
            gap = _segment_distance(hand.center, previous, self.pos)
            if gap <= best_gap:
                best, best_gap = hand, gap
        if best is not None:
            self.state, self.holder, self._lost = OrbState.HELD, best.hand_id, 0.0
            self._reset_hold()
            self.vel = (0.0, 0.0)
            self._ring = [x, y, 0.0]
            self.catches += 1
        for hand_id in [k for k, until in self._blocked.items() if until <= self._time]:
            del self._blocked[hand_id]

    # ---- Çizim ----

    def draw(self, frame, audio=None):
        """Parlama, kuyruk, çekirdek ve yakalama halkasını uint8 ROI toplamasıyla çizer."""
        k = self.intensity
        if k < 0.02:
            return
        color = tuple(float(c) for c in self._color)
        if self.is_crystal:
            self.crystals.draw(frame, color, k, audio)
            if self._ring is not None:
                self._draw_ring(frame, color)
            return
        n = len(self._trail)
        for index, (x, y) in enumerate(self._trail):  # eskiden yeniye: sönük ve küçük -> parlak
            bucket = min(int(index * len(self._dots) / max(n, 1)), len(self._dots) - 1)
            strength = k * 0.75 * ((index + 1) / max(n, 1)) ** 1.6
            self._add(frame, self._dots[bucket], x, y, color, strength)
        x, y = self.pos
        e = self._portal_k * self._portal_k * (3.0 - 2.0 * self._portal_k)
        self._add(frame, self._glow, x, y, color, k * (1.0 - 0.55 * e))
        white = tuple(0.85 * 255.0 + 0.15 * c for c in color)
        self._add(frame, self._core, x, y, white, k)
        if self._portal_k > 0.0:
            self._draw_portal(frame, color, k)
        elif self.portal_charge > config.ORB_PORTAL_RING_START / config.ORB_PORTAL_HOLD_SECONDS:
            self._draw_charge(frame, color, k)
        if self._ring is not None:
            self._draw_ring(frame, color)

    def _draw_charge(self, frame, color, k):
        """0.25-0.80 sn arası topun etrafında ince, dönen dolum halkası."""
        start = config.ORB_PORTAL_RING_START
        progress = (self._portal_charge - start) / (config.ORB_PORTAL_HOLD_SECONDS - start)
        radius = int(config.ORB_GLOW_RADIUS * 0.72)
        half = radius + 6
        mask = np.zeros((2 * half + 1, 2 * half + 1), np.uint8)
        center = (half, half)
        cv2.circle(mask, center, radius, 60, 1, cv2.LINE_AA)
        begin = math.degrees(self._time * 5.0)
        cv2.ellipse(mask, center, (radius, radius), 0, begin, begin + 360.0 * min(progress, 1.0), 255,
                    max(1, round(2 * config.UI_SCALE)), cv2.LINE_AA)
        bright = tuple(0.55 * 255.0 + 0.45 * c for c in color)
        self._add(frame, cv2.merge([mask] * 3), self.pos[0], self.pos[1], bright, k)

    def _halo(self, size):
        sprite = self._halo_cache.get(size)
        if sprite is None:
            sprite = cv2.resize(self._portal_halo, (size, size), interpolation=cv2.INTER_LINEAR)
            if len(self._halo_cache) > 24:
                self._halo_cache.clear()
            self._halo_cache[size] = sprite
        return sprite

    def _draw_portal(self, frame, color, k):
        """Portal: dış hale, ters dönen iki kesikli/dalgalı halka ve teğet kıvılcımlar.

        Yalnızca portalın kendi kutusunda (~230x230) uint8 maske ve toplama ile çizilir.
        """
        t = self._portal_k
        radius = self._portal_radius()
        scale = radius / config.ORB_PORTAL_RADIUS
        x, y = self.pos
        strength = k * t
        halo_size = int(self._portal_halo.shape[0] * scale) | 1
        if halo_size >= 9:
            self._add(frame, self._halo(halo_size), x, y, color, strength)
        half = int(config.ORB_PORTAL_RADIUS * 1.35)
        size = 2 * half + 1
        ring_a = np.zeros((size, size), np.uint8)
        ring_b = np.zeros((size, size), np.uint8)
        spark = np.zeros((size, size), np.uint8)
        spin = 1.0 + min(math.hypot(*self.vel) / 900.0, 1.5)
        thick = max(1, round(3 * config.UI_SCALE * max(scale, 0.4)))
        self._dashed_ring(ring_a, half, radius * 0.90, 0.07, 6, self._time * 1.7 * spin, 9, 0.62, thick)
        self._dashed_ring(ring_b, half, radius * 0.62, 0.10, 4, -self._time * 2.6 * spin, 6, 0.70, thick)
        for sx, sy, _, _, age in self._sparks:
            lx, ly = int(sx - x) + half, int(sy - y) + half
            if 1 <= lx < size - 1 and 1 <= ly < size - 1:
                fade = 1.0 - age / config.ORB_PORTAL_SPARK_LIFE
                cv2.circle(spark, (lx, ly), 1 if fade < 0.5 else 2, int(255 * fade), -1, cv2.LINE_AA)
        ring_a = cv2.add(ring_a, cv2.GaussianBlur(ring_a, (9, 9), 0))  # çevresine yumuşak ışıma
        ring_b = cv2.add(ring_b, cv2.GaussianBlur(ring_b, (7, 7), 0))
        bright = tuple(0.45 * 255.0 + 0.55 * c for c in color)  # dış halka: renk, parlatılmış
        white = (255.0, 245.0, 225.0)  # iç halka: beyaz-sıcak kontrast
        hot = (255.0, 250.0, 240.0)
        for mask, tone in ((ring_a, bright), (ring_b, white), (spark, hot)):
            self._add(frame, cv2.merge([mask] * 3), x, y, tone, strength)

    @staticmethod
    def _dashed_ring(mask, half, radius, wave, lobes, phase, dashes, duty, thickness):
        """Dalgalı, kesikli halka: yarıçap lobes kadar dalgalanır, 'dashes' parçaya bölünür."""
        step = TAU / dashes
        for d in range(dashes):
            a0 = phase + d * step
            angles = np.linspace(a0, a0 + step * duty, 7)
            rad = radius * (1.0 + wave * np.sin(lobes * angles + phase * 1.5))
            pts = np.stack([half + rad * np.cos(angles), half + rad * np.sin(angles)], 1)
            cv2.polylines(mask, [np.round(pts).astype(np.int32)], False, 255, thickness, cv2.LINE_AA)

    def _draw_ring(self, frame, color):
        cx, cy, age = self._ring
        t = min(age / config.ORB_RING_SECONDS, 1.0)
        radius = config.ORB_CATCH_RADIUS * (0.3 + 0.85 * (1.0 - (1.0 - t) ** 2))  # hızlı açılıp yavaşlar
        height, width = frame.shape[:2]
        half = int(radius) + 8
        x1, y1 = max(int(cx) - half, 0), max(int(cy) - half, 0)
        x2, y2 = min(int(cx) + half + 1, width), min(int(cy) + half + 1, height)
        if x2 <= x1 or y2 <= y1:
            return
        ring = np.zeros((y2 - y1, x2 - x1), np.uint8)
        thickness = max(1, round(config.UI_SCALE * (2 + 5 * (1.0 - t))))
        cv2.circle(ring, (int(cx) - x1, int(cy) - y1), int(radius), 255, thickness, cv2.LINE_AA)
        ring = cv2.GaussianBlur(ring, (5, 5), 0)
        fade = (1.0 - t) ** 1.5
        bright = tuple(0.5 * 255.0 + 0.5 * c for c in color)
        area = frame[y1:y2, x1:x2]
        tone = cv2.multiply(cv2.merge([ring] * 3), (bright[0] * fade, bright[1] * fade, bright[2] * fade, 0.0),
                            scale=1.0 / 255.0)
        cv2.add(area, tone, dst=area)

    @staticmethod
    def _add(frame, sprite, x, y, color, strength):
        """Sprite'ı (x, y) merkezli, yalnızca kendi kutusunda ışık gibi (toplama) ekler."""
        if strength < 0.01:
            return
        height, width = frame.shape[:2]
        sh, sw = sprite.shape[:2]
        left, top = int(x) - sw // 2, int(y) - sh // 2
        x1, y1 = max(left, 0), max(top, 0)
        x2, y2 = min(left + sw, width), min(top + sh, height)
        if x2 <= x1 or y2 <= y1:
            return
        area = frame[y1:y2, x1:x2]
        part = sprite[y1 - top:y2 - top, x1 - left:x2 - left]
        tone = cv2.multiply(part, (color[0] * strength, color[1] * strength, color[2] * strength, 0.0),
                            scale=1.0 / 255.0)
        cv2.add(area, tone, dst=area)


class AudioMod(NamedTuple):
    """Işık motoruna giden ses modülasyonu: parlaklık çarpanları ve isteğe bağlı renk."""

    base_mult: float = 1.0  # tüm kare (bölge yokken) için
    region_mult: tuple = ()  # control.regions sırasıyla
    color: tuple = None  # (R, G, B) veya None: kullanıcının rengi korunur
    orb_mult: float = 1.0  # ışık topu / portal parlaması: yoğunluk ve yarıçap çarpanı
    lantern_mult: float = 1.0  # fener demeti: parlaklık ve yarıçap çarpanı


class AudioLightMapper:
    """AudioState'i ışık modülasyonuna çevirir: PULSE, BEAT, BANDS.

    Parlaklık, kullanıcının ayarını merkez alan bir çarpandır (AUDIO_MULT_MIN..MAX).
    Sessizlikte çarpan 1.0'dır (ışık dokunulmaz); ses geldikçe 0.65x-1.35x arasında gezer.
    """

    def __init__(self):
        self.style = 0
        self._palette_index = 0
        self._color = np.array(config.AUDIO_PALETTE[0], np.float32)
        self._beat_seen = None
        self._flash = 0.0

    @property
    def style_name(self):
        return config.AUDIO_STYLES[self.style]

    def cycle_style(self):
        self.style = (self.style + 1) % len(config.AUDIO_STYLES)
        self._flash = 0.0
        return self.style_name

    def update(self, state, region_count, dt):
        """Ses durumundan kare için AudioMod üretir. Mikrofon verisi yoksa nötr (None) döner."""
        if not state.available:
            self._beat_seen = state.beat_id
            self._flash = 0.0
            return None
        name = self.style_name
        if self._beat_seen is None:
            self._beat_seen = state.beat_id
        new_beat = state.beat_id != self._beat_seen
        self._beat_seen = state.beat_id
        self._flash = max(self._flash - config.AUDIO_FLASH_DECAY * dt, 0.0)

        color = None
        if name == "BEAT":
            if new_beat:
                self._palette_index = (self._palette_index + 1) % len(config.AUDIO_PALETTE)
                self._flash = config.AUDIO_BEAT_FLASH
            target = np.array(config.AUDIO_PALETTE[self._palette_index], np.float32)
            self._color += config.AUDIO_COLOR_EMA * (target - self._color)
            color = tuple(int(round(v)) for v in self._color)

        presence = min(state.level * config.AUDIO_PRESENCE_GAIN, 1.0)
        overall = min(0.5 * state.level + 0.5 * state.bass + self._flash, 1.0)
        base = self._mult(overall, presence)
        if name == "BANDS":
            bands = (state.bass, state.mid, state.treble)
            if region_count == 1:
                regions = (self._mult(state.bass, presence),)
            else:
                regions = tuple(self._mult(bands[i % 3], presence) for i in range(region_count))
        else:
            regions = (base,) * region_count
        pulse = 1.0 + (config.AUDIO_PULSE_MIN + (config.AUDIO_PULSE_MAX - config.AUDIO_PULSE_MIN)
                       * state.bass - 1.0) * presence
        return AudioMod(base, regions, color, pulse, pulse)

    @staticmethod
    def _mult(drive, presence):
        raw = config.AUDIO_MULT_MIN + (config.AUDIO_MULT_MAX - config.AUDIO_MULT_MIN) * drive
        return 1.0 + (raw - 1.0) * presence
