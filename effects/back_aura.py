"""Kişinin arkasında kalan ses tepkili katman: siluet halesi (AURA), yay spektrumu
(SPECTRUM) ve tam genişlikte neon dalga (WAVE).

Hale ve spektrum kişi maskesinin 1/4 çözünürlüğünde, dalga 1/2 çözünürlükte çizilir; hepsi maskeyle
kesilip kareye eklenir ve kişinin içindeki pikseller hiç değişmez.
"""

import math

import cv2
import numpy as np

import config
from .audio_wave import FAMILIES, draw_family, draw_line
from .common import TAU, shift_hue, spectrum_of, theme_color

_KERNEL = np.ones((3, 3), np.uint8)
_SHIFT = 4  # cv2 çizimlerinde alt piksel hassasiyeti (1/16)
_TINY = 4  # geniş haleler 1/4 maskenin de 1/4'ünde bulanıklaştırılır
_BANDS = config.AUDIO_SPECTRUM_BANDS
_WAVE_SCALE = 2  # dalga 1/2 çözünürlükte çizilir: ince şeritler keskin kalır
_WAVE_FAMILIES = tuple(family._replace(ribbons=min(family.ribbons, 6)) for family in FAMILIES)
_WAVE_IDLE = (1.0, 0.8, 0.5)  # sessizlikteki seviyenin bas, mid ve tiz ailelerine oranı


def _wave_colors(theme):
    """Bas, mid ve tiz ailelerinin renkleri (3, 3): temadan türer; tema yoksa mor, mavi, camgöbeği."""
    if theme is None:
        return np.array([family.color for family in _WAVE_FAMILIES], np.float32)
    main = np.array(theme, np.float32)
    return np.stack((main, shift_hue(theme, config.BACK_AURA_BAR_HUE), main + 0.7 * (255.0 - main)))


class BackAuraSystem:
    """Her karede önce update(), sonra ışık motorunun çıktısı üzerine draw() çağrılır."""

    def __init__(self):
        self.levels = {name: 0.0 for name in config.BACK_AURA_MODES if name != "OFF"}
        self.rings = []  # yayılan bas halkalarının yaşları, sn
        self.center = None  # kişinin yumuşatılmış kütle merkezi, 1/4 piksel; None: kişi yok
        self._radius = 0.0  # kişiyle aynı alanlı dairenin yarıçapı, 1/4 piksel
        self._color = None
        self._wave_color = None  # dalga ailelerinin renkleri (3, 3)
        self._phase = np.array((0.0, 2.1, 4.2))  # dalga ailelerinin akışı
        self._time = 0.0
        self._flash = 0.0
        self._beat_seen = None
        self._drive = np.zeros(3 + _BANDS, np.float32)  # bas, mid, tiz, spektrum
        self._full = None
        self._taper_cache = None  # ((height, width), taper_bgr)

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
        theme = theme_color(control)
        color = np.array(theme or config.BACK_AURA_DEFAULT_COLOR, np.float32)
        self._color = color if self._color is None else self._color + fade * (color - self._color)
        colors = _wave_colors(theme)
        self._wave_color = (colors if self._wave_color is None
                            else self._wave_color + fade * (colors - self._wave_color))
        for index, family in enumerate(_WAVE_FAMILIES):
            self._phase[index] += dt * family.speed * (0.4 + 0.8 * float(self._drive[index]))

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

    def draw(self, frame, person_mask, lantern_level=0.0):
        """Efekti yalnızca arka plan piksellerine ekler (yerinde). Maske veya kişi yoksa çizmez.

        lantern_level: El Feneri odayı ne kadar kararttı (0..1); katman aynı oranda söner.
        """
        strength = 1.0 - min(max(lantern_level, 0.0), 1.0)
        if person_mask is None or self.center is None or not self.active or strength <= 0.0:
            return
        # Maskesi tam 1 olan hücrenin komşuları da sıfırlanır: büyütme sırasında ara değerler
        # kişinin içine sızmasın.
        room = np.where(cv2.dilate(person_mask, _KERNEL) >= 0.999, np.float32(0.0),
                        1.0 - person_mask) * np.float32(strength)
        aura, spectrum, wave = (self.levels[name] for name in ("AURA", "SPECTRUM", "WAVE"))
        if aura > 0.0 or spectrum > 0.0:
            self._draw_glow(frame, person_mask, room, aura, spectrum)
        if wave > 0.0:
            self._draw_wave(frame, room * np.float32(wave))

    @staticmethod
    def _tint_gray(gray, color):
        """Tek kanallı float32/uint8 görüntüyü OpenCV SIMD ile 3 kanallı BGR renge çarpar."""
        scalar = (float(color[0]), float(color[1]), float(color[2]), 0.0)
        return cv2.multiply(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), scalar)

    def _draw_glow(self, frame, person_mask, room, aura, spectrum):
        """AURA ve SPECTRUM: 1/4 çözünürlükte hale, halkalar ve çubuklar."""
        light = self._halo(person_mask, aura, spectrum)
        if self.rings and aura > 0.0:
            rings = self._draw_rings(person_mask.shape)
            cv2.add(light, self._tint_gray(rings, self._color * aura), dst=light)
        if spectrum > 0.0:
            cv2.addWeighted(light, 1.0, self._draw_bars(person_mask.shape), float(spectrum), 0.0, dst=light)
        room3 = cv2.cvtColor(room, cv2.COLOR_GRAY2BGR)
        cv2.multiply(light, room3, dst=light)
        self._add(frame, cv2.convertScaleAbs(light))

    def _wave_taper(self, span_h, width):
        cached = self._taper_cache
        if cached is None or cached[0] != (span_h, width):
            edge = np.clip(np.minimum(np.arange(width), np.arange(width)[::-1]) / (0.22 * width), 0.0, 1.0)
            taper = np.round(255 * (0.15 + 0.85 * edge * edge * (3.0 - 2.0 * edge))).astype(np.uint8)
            self._taper_cache = ((span_h, width), cv2.cvtColor(np.tile(taper, (span_h, 1)), cv2.COLOR_GRAY2BGR))
        return self._taper_cache[1]

    def _draw_wave(self, frame, room):
        """WAVE: kütle merkezi hizasında tam genişlikte akan dalga; yalnızca kendi şeridi işlenir."""
        height, width = frame.shape[0] // _WAVE_SCALE, frame.shape[1] // _WAVE_SCALE
        span = config.BACK_AURA_WAVE_HEIGHT / _WAVE_SCALE
        middle = float(self.center[1]) * config.MASK_SCALE / _WAVE_SCALE
        top, bottom = max(int(middle - span / 2), 0), min(int(middle + span / 2) + 1, height)
        if bottom - top < 2:
            return
        breath = 0.5 + 0.5 * math.sin(TAU * self._time / config.BACK_AURA_BREATH_SECONDS)
        idle = config.BACK_AURA_WAVE_IDLE * (0.6 + 0.4 * breath)
        loudness = float(self._drive[:3].max())
        x = np.linspace(0.0, 1.0, width // 6)
        span_h = bottom - top
        light = np.zeros((span_h, width, 3), np.uint8)
        layer = np.empty_like(light)
        for index, family in enumerate(_WAVE_FAMILIES):  # kesişimler toplanıp parlar
            layer.fill(0)
            level = max(float(self._drive[index]), idle * _WAVE_IDLE[index])
            draw_family(layer, family._replace(color=self._wave_color[index]), x, middle - top, span,
                        level, loudness, self._flash, self._phase[index], self._drive[3:])
            cv2.add(light, layer, dst=light)
        # Uçlarda üst üste binen şeritler tek ince çizgi kalsın.
        cv2.multiply(light, self._wave_taper(span_h, width), dst=light, scale=1.0 / 255.0)
        layer.fill(0)
        draw_line(layer, x, middle - top, self._wave_color[2] * (0.45 + 0.15 * breath + 0.3 * self._flash))
        cv2.add(light, layer, dst=light)
        # Hale yarı boyutta bulanıklaştırılır: aynı yumuşaklık, dörtte bir iş.
        tiny = cv2.resize(light, (width // 2, max(span_h // 2, 1)), interpolation=cv2.INTER_AREA)
        tiny = cv2.GaussianBlur(tiny, (0, 0), config.BACK_AURA_WAVE_GLOW_SIGMA / (2 * _WAVE_SCALE))
        halo = cv2.resize(tiny, (width, span_h), dst=layer, interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(light, 1.0, halo, 1.6 + 0.8 * self._flash, 0.0, dst=light)

        keep = cv2.resize(room, (width, height), interpolation=cv2.INTER_LINEAR)[top:bottom]
        keep_bgr = cv2.cvtColor(cv2.convertScaleAbs(keep, alpha=255.0), cv2.COLOR_GRAY2BGR)
        cv2.multiply(light, keep_bgr, dst=light, scale=1.0 / 255.0)
        area = frame[top * _WAVE_SCALE:bottom * _WAVE_SCALE, :width * _WAVE_SCALE]
        cv2.add(area, cv2.resize(light, (area.shape[1], area.shape[0]),
                                 interpolation=cv2.INTER_LINEAR), dst=area)

    def _halo(self, mask, aura, spectrum):
        """Siluetten dışa sönen katmanlar (float32, 0..255). SPECTRUM yalnızca dış katmanı kullanır.

        Geniş dış ve orta haleler 1/16 (tiny) çözünürlükte renklendirilip toplanır, tek seferde 1/4'e büyütülür.
        """
        bass, mid, treble = (float(v) for v in self._drive[:3])
        breath = 0.5 + 0.5 * math.sin(TAU * self._time / config.BACK_AURA_BREATH_SECONDS)
        idle = config.BACK_AURA_IDLE * (0.6 + 0.4 * breath)
        height, width = mask.shape
        tiny = cv2.resize(mask, (width // _TINY, height // _TINY), interpolation=cv2.INTER_AREA)

        def blur_tiny(sigma_px):
            sigma = sigma_px / (config.MASK_SCALE * _TINY)
            return cv2.GaussianBlur(tiny, (0, 0), sigma)

        wide = config.BACK_AURA_OUTER_SIGMA * (1.0 + config.BACK_AURA_BASS_SPREAD * bass
                                               + 0.12 * breath)
        outer = (idle + 0.55 * bass) * (aura + 0.6 * spectrum)
        tiny_light = self._tint_gray(blur_tiny(wide), self._color * outer)
        if aura > 0.0:
            tinted = shift_hue(self._color, config.BACK_AURA_MID_HUE * mid)
            cv2.add(tiny_light, self._tint_gray(
                blur_tiny(config.BACK_AURA_MID_SIGMA), tinted * ((0.5 * idle + 0.6 * mid) * aura)
            ), dst=tiny_light)
        light = cv2.resize(tiny_light, (width, height), interpolation=cv2.INTER_LINEAR)
        if aura > 0.0:
            near = cv2.GaussianBlur(mask, (0, 0), config.BACK_AURA_INNER_SIGMA / config.MASK_SCALE)
            bright = self._color + 0.5 * (255.0 - self._color)
            cv2.add(light, self._tint_gray(near, bright * ((0.4 * idle + 0.9 * treble) * aura)), dst=light)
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
        return cv2.GaussianBlur(layer, (0, 0), 3.0).astype(np.float32) * np.float32(1.0 / 255.0)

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
            color = shift_hue(self._color, config.BACK_AURA_BAR_HUE * band / (_BANDS - 1))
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
