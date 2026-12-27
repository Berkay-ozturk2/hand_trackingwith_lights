"""Kelebek pozunda avuçlardan çıkan parçacıklar: ateşböceği, köz ve kar tanesi; önceden çizilmiş sprite'larla."""

import math

import cv2
import numpy as np

import config

from .common import TAU, _bake_glow

_TURN_STEPS = 10  # kar tanesinin dönüşü bu kadar adımda önceden çizilir
_SIZE_BUCKETS = 4  # parçacık boyu bu kadar boy sınıfına yuvarlanır


def _centered(alpha, shine):
    """Kare, merkezli sprite: (alfa, parlak bölge, merkez x, merkez y); ikisi de 3 kanallı uint8."""
    return alpha, shine, alpha.shape[1] // 2, alpha.shape[0] // 2


def _bake_firefly(size):
    """Yumuşak hale içinde parlak nokta."""
    return _centered(_bake_glow(size, lambda d: 0.55 * (1.0 - d) ** 2 + 0.9 * np.exp(-(d / 0.22) ** 2)),
                     _bake_glow(size, lambda d: np.exp(-(d / 0.20) ** 2)))


def _bake_ember(size):
    """Dikey, uzamış köz kıvılcımı: dar sıcak çekirdek ve zayıf hale."""
    radius = max(int(size), 2)
    axis = np.arange(-radius, radius + 1, dtype=np.float32) / radius
    stretched = np.sqrt((axis[None, :] * 2.2) ** 2 + axis[:, None] ** 2)
    core = np.exp(-(stretched / 0.38) ** 2) * (stretched < 1.0)
    halo = _bake_glow(radius, lambda d: 0.35 * (1.0 - d) ** 2)
    core = cv2.merge([np.round(255.0 * core).astype(np.uint8)] * 3)
    return _centered(cv2.add(core, halo), cv2.multiply(core, core, scale=1.0 / 255.0))


def _bake_snowflake(size, turn):
    """6 kollu kar tanesi; turn 0..1, bir kol aralığı (60 derece) içindeki dönüş."""
    half = int(size) + 4
    alpha = np.zeros((2 * half + 1, 2 * half + 1), np.uint8)
    fixed = 1 << 4  # 1/16 alt piksel

    def point(radius, angle, base=(0.0, 0.0)):
        return base[0] + radius * math.cos(angle), base[1] + radius * math.sin(angle)

    def line(a, b):
        cv2.line(alpha, *(tuple(round((half + v) * fixed) for v in p) for p in (a, b)), 255,
                 max(1, round(config.UI_SCALE)), cv2.LINE_AA, 4)

    for arm in range(6):
        angle = TAU * (arm + turn) / 6.0
        line((0.0, 0.0), point(size, angle))
        for along, length in ((0.45, 0.30), (0.72, 0.22)):  # kolların yan dalları
            joint = point(along * size, angle)
            for side in (-1.0, 1.0):
                line(joint, point(length * size, angle + side * TAU / 6.0, joint))
    glow = cv2.GaussianBlur(alpha, (0, 0), 1.6 * config.UI_SCALE)
    soft = cv2.addWeighted(alpha, 0.9, glow, 0.7, 0.0)
    return _centered(cv2.merge([soft] * 3), cv2.merge([alpha] * 3))


_BUTTERFLY, _FIREFLY, _EMBERS, _SNOW = range(len(config.PARTICLE_THEMES))


class ParticleSystem:
    """En fazla PARTICLE_MAX_COUNT parçacığı yöneten, kare başına hafif parçacık sistemi.

    Yeni parçacıklar seçili temada doğar; tema değişince havadakiler kendi biçiminde söner.
    BUTTERFLY teması burada parçacık üretmez: kristal kelebekler effects/butterfly.py'dedir.
    """

    def __init__(self, seed=None):
        self._rng = np.random.default_rng(seed)
        self._carry = 0.0
        self._count = 0
        n = config.PARTICLE_MAX_COUNT
        # Parçacık başına sütunlar; dizi başına bir değer
        self._origin = np.zeros((n, 2), np.float32)
        self._age = np.zeros(n, np.float32)
        self._life = np.ones(n, np.float32)
        self._rise = np.zeros(n, np.float32)
        self._sway = np.zeros((n, 3), np.float32)  # genlik, frekans, faz
        self._flap = np.zeros((n, 2), np.float32)  # frekans, faz
        self._color = np.zeros((n, 3), np.uint8)
        self._bucket = np.zeros(n, np.int32)
        self._kind = np.zeros(n, np.int32)  # config.PARTICLE_THEMES sırası
        self._wobble = np.zeros(n, np.float32)  # dikey salınım genliği
        self._theme = _BUTTERFLY
        # sprite'lar açılışta bir kez çizilir: tema -> [boy sınıfı][dönüş adımı]
        bakers = {_FIREFLY: lambda size: [_bake_firefly(size)], _EMBERS: lambda size: [_bake_ember(size)],
                  _SNOW: lambda size: [_bake_snowflake(size, step / _TURN_STEPS) for step in range(_TURN_STEPS)]}
        self._theme_sprites = {}
        for kind, bake in bakers.items():
            low, high = config.PARTICLE_STYLES[config.PARTICLE_THEMES[kind]].size
            self._theme_sprites[kind] = [bake(size) for size in np.linspace(low, high, _SIZE_BUCKETS)]

    @property
    def count(self):
        return self._count

    @property
    def theme(self):
        """Kelebek pozunun çıkaracağı tema (ASCII; HUD'da gösterilir)."""
        return config.PARTICLE_THEMES[self._theme]

    def cycle_theme(self):
        """P tuşu: sıradaki parçacık temasına geçer ve adını döndürür."""
        self._theme = (self._theme + 1) % len(config.PARTICLE_THEMES)
        return self.theme

    def set_theme(self, name):
        """Adı verilen temaya geçer (preset yükleme); havadaki parçacıklar kendi temasında kalır."""
        self._theme = config.PARTICLE_THEMES.index(name)

    def clear(self):
        self._count = 0
        self._carry = 0.0

    def update(self, dt, source=None):
        """Parçacıkları ilerletir. source: poz sürüyorsa (iki başparmağın ortası, parmak uçları)."""
        dt = min(max(dt, 0.0), 0.1)
        n = self._count
        self._age[:n] += dt
        alive = self._age[:n] < self._life[:n]
        if not alive.all():
            keep = np.flatnonzero(alive)
            for column in (self._origin, self._age, self._life, self._rise, self._sway,
                           self._flap, self._bucket, self._color, self._kind, self._wobble):
                column[:len(keep)] = column[keep]
            self._count = len(keep)

        if source is None or self._theme == _BUTTERFLY:
            self._carry = 0.0
            return
        style = config.PARTICLE_STYLES[self.theme]
        self._carry += config.PARTICLE_RATE * style.rate * dt
        spawn = int(self._carry)
        self._carry -= spawn
        for _ in range(min(spawn, config.PARTICLE_MAX_COUNT - self._count)):
            self._spawn(source, style)

    def _spawn(self, source, style):
        rng, i = self._rng, self._count
        origin, tips = source
        # Yarısı iki başparmağın birleştiği noktadan, kalanı parmak uçlarından
        x, y = tips[rng.integers(len(tips))] if len(tips) and rng.random() < 0.5 else origin
        self._origin[i] = (x + rng.normal(0, 6 * config.UI_SCALE), y + rng.normal(0, 6 * config.UI_SCALE))
        self._age[i] = 0.0
        self._kind[i] = self._theme
        self._style_particle(i, style)
        self._count += 1

    def _style_particle(self, i, style):
        """Temanın hareketi, boyu ve rengi."""
        rng = self._rng
        self._life[i] = rng.uniform(*style.life)
        self._rise[i] = rng.uniform(*style.rise)
        self._sway[i] = rng.uniform(*style.sway), rng.uniform(*style.sway_hz), rng.uniform(0, TAU)
        self._wobble[i] = rng.uniform(*style.wobble)
        self._flap[i] = rng.uniform(*style.flap_hz) * rng.choice((-1.0, 1.0)), rng.uniform(0, TAU)
        self._bucket[i] = rng.integers(_SIZE_BUCKETS)
        self._color[i] = style.palette[rng.integers(len(style.palette))]

    def _positions(self):
        """Parçacıkların anlık (x, y) konumları, piksel."""
        n = self._count
        age, sway, wobble = self._age[:n], self._sway[:n], self._wobble[:n]
        xs = self._origin[:n, 0] + sway[:, 0] * np.sin(TAU * sway[:, 1] * age + sway[:, 2])
        ys = self._origin[:n, 1] - self._rise[:n] * age
        # Farklı frekanslı ikinci salınım düz yolu organik kıvrımlara çevirir.
        curl = TAU * 0.63 * sway[:, 1] * age
        xs = xs + 0.5 * wobble * np.sin(1.9 * curl)
        ys = ys + wobble * np.sin(curl)
        return xs, ys

    def draw(self, frame):
        """Parçacıkları karenin üzerine, her biri kendi ROI'sinde uint8 harmanlamayla çizer."""
        n = self._count
        if n == 0:
            return
        age = self._age[:n]
        # Konum, dönüş ve sönme tüm parçacıklar için tek seferde (vektörel) hesaplanır
        xs, ys = self._positions()
        flap = self._flap[:n]
        life = self._life[:n]
        fade_in = np.minimum(age / config.PARTICLE_FADE_IN, 1.0)
        t = np.clip((life - age) / config.PARTICLE_FADE_OUT, 0.0, 1.0)
        fades = fade_in * t * t * (3.0 - 2.0 * t)  # smoothstep: ömür bitince yumuşakça söner
        kind, turn = self._kind[:n], flap[:, 0] * age + flap[:, 1] / TAU
        # Ateşböceği yavaşça nabız atar, köz titrek yanar, kar tanesi döner.
        pulse = 0.5 + 0.5 * np.sin(TAU * turn)
        fades = np.where(kind == _FIREFLY, fades * (0.25 + 0.75 * pulse * pulse), fades)
        fades = np.where(kind == _EMBERS, fades * (0.65 + 0.35 * pulse), fades)
        steps = np.where(kind == _SNOW, (turn % 1.0 * _TURN_STEPS).astype(np.int32) % _TURN_STEPS, 0)
        buckets = self._bucket[:n]
        for i in range(n):
            if fades[i] > 0.01:
                self._blit(frame, self._theme_sprites[kind[i]][buckets[i]][steps[i]], int(xs[i]), int(ys[i]),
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
