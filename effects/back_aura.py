"""Kişinin arkasında kalan ses tepkili katman: siluet halesi (AURA) ve yay spektrumu (SPECTRUM).

Her şey kişi maskesinin 1/4 çözünürlüğünde çizilir, maskeyle kesilir ve kareye eklenir; kişinin
içindeki pikseller hiç değişmez.
"""

import colorsys
import math

import cv2
import numpy as np

import config
from .common import TAU, theme_color

_KERNEL = np.ones((3, 3), np.uint8)
_SHIFT = 4  # cv2 çizimlerinde alt piksel hassasiyeti (1/16)
_TINY = 4  # geniş haleler 1/4 maskenin de 1/4'ünde bulanıklaştırılır
_BANDS = config.AUDIO_SPECTRUM_BANDS


def _shift_hue(bgr, turn):
    """(B, G, R) rengin tonunu `turn` tam tur kadar kaydırır."""
    h, s, v = colorsys.rgb_to_hsv(*(float(c) / 255.0 for c in reversed(bgr)))
    rgb = colorsys.hsv_to_rgb((h + turn) % 1.0, s, v)
    return np.array(rgb[::-1], np.float32) * 255.0


def spectrum_of(audio):
    """16 bant; AudioState'te spektrum yoksa bas/mid/tiz değerlerinden türetilir."""
    if len(audio.spectrum) == _BANDS:
        return np.array(audio.spectrum, np.float32)
    anchors = np.array((0.15, 0.5, 0.85)) * (_BANDS - 1)
    return np.interp(np.arange(_BANDS), anchors,
                     (audio.bass, audio.mid, audio.treble)).astype(np.float32)


class BackAuraSystem:
    """Her karede önce update(), sonra ışık motorunun çıktısı üzerine draw() çağrılır."""

    def __init__(self):
        self.levels = {name: 0.0 for name in config.BACK_AURA_MODES if name != "OFF"}
        self.rings = []  # yayılan bas halkalarının yaşları, sn
        self.center = None  # kişinin yumuşatılmış kütle merkezi, 1/4 piksel; None: kişi yok
        self._radius = 0.0  # kişiyle aynı alanlı dairenin yarıçapı, 1/4 piksel
        self._color = None
        self._time = 0.0
        self._flash = 0.0
        self._beat_seen = None
        self._drive = np.zeros(3 + _BANDS, np.float32)  # bas, mid, tiz, spektrum
        self._full = None

    @property
    def active(self):
        return any(level > 0.0 for level in self.levels.values())

    def update(self, dt, control, person_mask, audio=None):
        """Seviyeleri, rengi, kişi konumunu ve vuruş animasyonlarını ilerletir."""
        dt = min(max(dt, 0.0), 0.1)
        self._time += dt
        mode = "OFF" if control.lights_off else control.back_aura
        fade = 1.0 - math.exp(-dt / config.BACK_AURA_FADE_TAU)
        for name, level in self.levels.items():
            goal = 1.0 if name == mode else 0.0
            level += fade * (goal - level)
            self.levels[name] = 0.0 if goal == 0.0 and level < 0.01 else level

        self._update_audio(dt, audio, mode)
        self._track_person(dt, person_mask)
        color = np.array(theme_color(control) or config.BACK_AURA_DEFAULT_COLOR, np.float32)
        self._color = color if self._color is None else self._color + fade * (color - self._color)

    def _update_audio(self, dt, audio, mode):
        self.rings = [age + dt for age in self.rings if age + dt < config.BACK_AURA_RING_SECONDS]
        self._flash *= math.exp(-dt * config.AUDIO_FLASH_DECAY)
        goal = np.zeros_like(self._drive)
        if audio is None or not audio.available:
            self._beat_seen = None  # ses geri gelince eski sayaçla farktan sahte vuruş doğmasın
        else:
            goal[:3] = audio.bass, audio.mid, audio.treble
            goal[3:] = spectrum_of(audio)
            if self._beat_seen is not None and audio.beat_id > self._beat_seen:
                self._flash = 1.0
                if mode == "AURA":
                    self.rings.append(0.0)
            self._beat_seen = audio.beat_id
        self._drive += (1.0 - math.exp(-dt / config.BACK_AURA_AUDIO_TAU)) * (goal - self._drive)

    def _track_person(self, dt, person_mask):
        moments = None if person_mask is None else cv2.moments(person_mask)
        if moments is None or moments["m00"] < config.BACK_AURA_MIN_AREA * person_mask.size:
            self.center = None
            return
        area = moments["m00"]
        goal = np.array((moments["m10"] / area, moments["m01"] / area))
        radius = math.sqrt(area / math.pi)
        if self.center is None:
            self.center, self._radius = goal, radius
        else:
            k = 1.0 - math.exp(-dt / config.BACK_AURA_FOLLOW_TAU)
            self.center = self.center + k * (goal - self.center)
            self._radius += k * (radius - self._radius)

    def draw(self, frame, person_mask):
        """Efekti yalnızca arka plan piksellerine ekler (yerinde). Maske veya kişi yoksa çizmez."""
        if person_mask is None or self.center is None or not self.active:
            return
        aura, spectrum = self.levels["AURA"], self.levels["SPECTRUM"]
        light = self._halo(person_mask, aura, spectrum)
        if self.rings and aura > 0.0:
            light += self._draw_rings(person_mask.shape)[..., None] * (self._color * aura)
        if spectrum > 0.0:
            light += self._draw_bars(person_mask.shape) * np.float32(spectrum)

        # Maskesi tam 1 olan hücrenin komşuları da sıfırlanır: büyütme sırasında ara değerler
        # kişinin içine sızmasın.
        room = np.where(cv2.dilate(person_mask, _KERNEL) >= 0.999, np.float32(0.0),
                        1.0 - person_mask)
        self._add(frame, cv2.convertScaleAbs(light * room[..., None]))

    def _halo(self, mask, aura, spectrum):
        """Siluetten dışa sönen katmanlar (float32, 0..255). SPECTRUM yalnızca dış katmanı kullanır."""
        bass, mid, treble = (float(v) for v in self._drive[:3])
        breath = 0.5 + 0.5 * math.sin(TAU * self._time / config.BACK_AURA_BREATH_SECONDS)
        idle = config.BACK_AURA_IDLE * (0.6 + 0.4 * breath)
        height, width = mask.shape
        tiny = cv2.resize(mask, (width // _TINY, height // _TINY), interpolation=cv2.INTER_AREA)

        def spread(sigma_px):
            sigma = sigma_px / (config.MASK_SCALE * _TINY)
            return cv2.resize(cv2.GaussianBlur(tiny, (0, 0), sigma), (width, height),
                              interpolation=cv2.INTER_LINEAR)

        wide = config.BACK_AURA_OUTER_SIGMA * (1.0 + config.BACK_AURA_BASS_SPREAD * bass
                                               + 0.12 * breath)
        outer = (idle + 0.55 * bass) * (aura + 0.6 * spectrum)
        light = spread(wide)[..., None] * (self._color * outer)
        if aura > 0.0:
            tinted = _shift_hue(self._color, config.BACK_AURA_MID_HUE * mid)
            light += spread(config.BACK_AURA_MID_SIGMA)[..., None] * (
                tinted * np.float32((0.5 * idle + 0.6 * mid) * aura))
            near = cv2.GaussianBlur(mask, (0, 0), config.BACK_AURA_INNER_SIGMA / config.MASK_SCALE)
            bright = self._color + 0.5 * (255.0 - self._color)
            light += near[..., None] * (bright * np.float32((0.4 * idle + 0.9 * treble) * aura))
        return light

    def _draw_rings(self, shape):
        """Kütle merkezinden yayılan bas halkaları (float32, 0..1)."""
        layer = np.zeros(shape, np.uint8)
        center = self._point(*self.center)
        for age in self.rings:
            radius = 0.6 * self._radius + config.BACK_AURA_RING_SPEED / config.MASK_SCALE * age
            strength = (1.0 - age / config.BACK_AURA_RING_SECONDS) ** 1.5
            cv2.circle(layer, center, round(radius * (1 << _SHIFT)), round(255 * strength), 6,
                       cv2.LINE_AA, _SHIFT)
        return cv2.GaussianBlur(layer, (0, 0), 3.0).astype(np.float32) / 255.0

    def _draw_bars(self, shape):
        """Omuzların arkasında, dikey eksene göre simetrik yay çubukları (float32, 0..255)."""
        height = shape[0]
        layer = np.zeros((*shape, 3), np.uint8)
        x = self.center[0]
        y = self.center[1] - 0.25 * self._radius  # kütle merkezinden omuz hizasına
        inner = min(max(1.25 * self._radius, 0.20 * height), 0.45 * height)
        span = config.BACK_AURA_BAR_LENGTH / config.MASK_SCALE
        gain = 0.65 + 0.35 * self._flash
        for band, value in enumerate(self._drive[3:]):
            wave = 0.5 + 0.5 * math.sin(TAU * self._time / config.BACK_AURA_BREATH_SECONDS
                                        - 0.5 * band)
            length = span * (0.08 + 0.05 * wave + 0.87 * float(value))
            angle = math.radians(config.BACK_AURA_ARC_DEGREES) * (band + 0.5) / _BANDS
            color = _shift_hue(self._color, config.BACK_AURA_BAR_HUE * band / (_BANDS - 1))
            color = tuple(float(c) for c in color * gain * (0.55 + 0.45 * float(value)))
            for side in (-1.0, 1.0):
                dx, dy = side * math.sin(angle), -math.cos(angle)
                cv2.line(layer, self._point(x + dx * inner, y + dy * inner),
                         self._point(x + dx * (inner + length), y + dy * (inner + length)),
                         color, 4, cv2.LINE_AA, _SHIFT)
        glow = cv2.GaussianBlur(layer, (0, 0), 4.0)
        return cv2.addWeighted(layer, 0.85, glow, 0.9 + 0.6 * self._flash, 0.0).astype(np.float32)

    @staticmethod
    def _point(x, y):
        return round(x * (1 << _SHIFT)), round(y * (1 << _SHIFT))

    def _add(self, frame, small):
        """1/4 katmanın yalnızca dolu dikdörtgenini büyütüp kareye ekler."""
        height, width = small.shape[:2]
        x, y, w, h = cv2.boundingRect(small.reshape(height, width * 3))
        if w == 0:
            return
        # Bir hücre pay: kutunun kenarı sıfır olsun, büyütme kesilmesin.
        x1, x2 = max(x // 3 - 1, 0), min((x + w - 1) // 3 + 2, width)
        y1, y2 = max(y - 1, 0), min(y + h + 1, height)
        if self._full is None or self._full.shape != frame.shape:
            self._full = np.empty_like(frame)
        scale = config.MASK_SCALE
        area = slice(y1 * scale, y2 * scale), slice(x1 * scale, x2 * scale)
        light = cv2.resize(small[y1:y2, x1:x2], ((x2 - x1) * scale, (y2 - y1) * scale),
                           dst=self._full[area], interpolation=cv2.INTER_LINEAR)
        cv2.add(frame[area], light, dst=frame[area])
