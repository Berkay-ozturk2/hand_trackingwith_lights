"""Sol alttaki neon ses dalgası (yalnızca önizleme).

Bas, mid ve tiz için üç dalga ailesi, uçlarda tek çizgide birleşen ince şeritlerle örülür. Tüm
hesap ve çizim küçük bir kutudadır (config.AUDIO_WAVE_SIZE); karenin geri kalanına dokunulmaz.
"""

import math
from typing import NamedTuple

import cv2
import numpy as np

import config
from .common import TAU, spectrum_of

_SHIFT = 4  # cv2 çizimlerinde alt piksel hassasiyeti (1/16)
_HORIZON = np.array((255, 215, 150), np.float32)  # sessizlik çizgisi, (B, G, R)


class WaveFamily(NamedTuple):
    color: tuple  # (B, G, R)
    height: float  # en yüksek genlik, kutu yüksekliğine oranı
    cycles: float  # kutu boyunca dalga sayısı
    speed: float  # akış hızı, radyan/sn; işareti yönü
    spread: float  # ilk ve son şerit arasındaki faz farkı, radyan
    ribbons: int
    bands: slice  # AudioState.spectrum içindeki bantları


FAMILIES = (  # arkadan öne: bas, mid, tiz
    WaveFamily((255, 50, 125), 0.35, 1.4, 1.7, 1.5, 7, slice(0, 5)),
    WaveFamily((255, 135, 25), 0.29, 2.4, -2.6, 1.3, 6, slice(5, 11)),
    WaveFamily((255, 245, 175), 0.19, 4.2, 4.4, 1.1, 5, slice(11, 16)),
)
_MAX_HEIGHT = 0.38  # vuruş gerilimiyle bile aşılmaz; hale kutunun içinde kalır


def _ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def draw_line(layer, x, y, color, thickness=1):
    """Alt piksel hassasiyetli yumuşak çizgi. x: 0..1 (katman genişliği), y: piksel."""
    points = np.stack((x * (layer.shape[1] - 1), np.broadcast_to(y, x.shape)), axis=1)
    points = np.round(points * (1 << _SHIFT)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(layer, [points], False, np.clip(color, 0, 255).tolist(), thickness,
                  cv2.LINE_AA, _SHIFT)


def draw_family(layer, family, x, center_y, span, level, loudness, flash, phase, spectrum,
                thickness=1):
    """Bir dalga ailesinin şeritlerini çizer; uçlarda hepsi center_y çizgisinde birleşir.

    x: 0..1 noktaları, span: genlik oranlarının uygulandığı yükseklik (piksel), spectrum: 16 bant.
    """
    visible = min(1.0, 5.0 * level)
    if visible < 0.02:
        return
    bands = spectrum[family.bands]
    # Ailenin kendi bantları ortadan uçlara doğru genliği dalgalandırır.
    texture = np.interp(np.abs(2.0 * x - 1.0), np.linspace(0.0, 1.0, len(bands)),
                        bands / max(float(bands.max()), 0.05))
    height = family.height * level ** 0.8 * (1.0 + 0.30 * flash)
    envelope = min(height, _MAX_HEIGHT) * span * np.sin(np.pi * x) ** 2 * (0.7 + 0.3 * texture)
    glow = visible * (0.55 + 0.30 * level + 0.15 * loudness)
    color = np.array(family.color, np.float32)
    angle = TAU * family.cycles * x
    for number in range(family.ribbons):
        t = number / (family.ribbons - 1)  # 0: en silik ve basık şerit, 1: ailenin çekirdeği
        shift = family.spread * (1.0 - t)
        wave = (0.78 * np.sin(angle + phase - shift)
                + 0.22 * np.sin(1.7 * angle - 0.6 * phase + 1.6 * shift))
        tone = color * glow * (0.28 + 0.72 * t * t)
        if number == family.ribbons - 1:
            tone = tone + visible * (45.0 + 110.0 * flash)  # çekirdek beyaza yaklaşır
        draw_line(layer, x, center_y + envelope * (0.35 + 0.65 * t) * wave, tone, thickness)


def wave_rect(shape):
    """Dalga kutusu (x, y, genişlik, yükseklik): karenin sol altı. Kare çok küçükse None."""
    margin = round(config.AUDIO_WAVE_MARGIN)
    width = min(round(config.AUDIO_WAVE_SIZE[0]), shape[1] - 2 * margin)
    height = min(round(config.AUDIO_WAVE_SIZE[1]), shape[0] - 2 * margin)
    if width < 40 or height < 24:
        return None
    return margin, shape[0] - margin - height, width, height


class AudioWaveVisualizer:
    """Her karede update(), ardından önizleme karesi üzerine draw() çağrılır."""

    def __init__(self):
        self.levels = np.zeros(3, np.float32)  # yumuşatılmış bas, mid, tiz
        self.loudness = 0.0
        self.flash = 0.0  # vuruş parlaması, 0..1
        self._spectrum = np.zeros(config.AUDIO_SPECTRUM_BANDS, np.float32)
        self._phase = np.array((0.0, 2.1, 4.2))
        self._time = 0.0
        self._pulse = 0.0
        self._beat_seen = None
        self._size = None

    def update(self, dt, audio=None):
        """Seviyeleri, akışı ve vuruş parlamasını ilerletir; ses yoksa dalga ufuk çizgisine iner."""
        dt = min(max(dt, 0.0), 0.1)
        self._time += dt
        levels, loudness = np.zeros_like(self.levels), 0.0
        spectrum = np.zeros_like(self._spectrum)
        if audio is None or not audio.available:
            self._beat_seen = None  # ses geri gelince eski sayaçtan sahte vuruş doğmasın
        else:
            levels[:] = np.clip((audio.bass, audio.mid, audio.treble), 0.0, 1.0)
            loudness = min(max(audio.level, 0.0), 1.0)
            spectrum[:] = spectrum_of(audio)
            if self._beat_seen is not None and audio.beat_id != self._beat_seen:
                self._pulse = 1.0
            self._beat_seen = audio.beat_id
        rise = 1.0 - math.exp(-dt / config.AUDIO_WAVE_RISE_TAU)
        fall = 1.0 - math.exp(-dt / config.AUDIO_WAVE_FALL_TAU)
        self.levels += np.where(levels > self.levels, rise, fall) * (levels - self.levels)
        self._spectrum += np.where(spectrum > self._spectrum, rise, fall) * (spectrum - self._spectrum)
        self.loudness += (rise if loudness > self.loudness else fall) * (loudness - self.loudness)
        self.flash += rise * (self._pulse - self.flash)  # anında değil, yumuşakça parlar
        self._pulse *= math.exp(-dt / config.AUDIO_WAVE_FLASH_TAU)
        for index, family in enumerate(FAMILIES):
            self._phase[index] += dt * family.speed * (0.6 + 0.8 * self.levels[index])

    def _prepare(self, width, height):
        """Kutu boyutuna bağlı sabit maskeler ve x noktaları."""
        self._size = (width, height)
        x = np.minimum(np.arange(width), np.arange(width)[::-1]) / width
        y = np.minimum(np.arange(height), np.arange(height)[::-1]) / height
        shade = _ease(x / 0.34)[None, :] * _ease(y / 0.36)[:, None]
        taper = 0.15 + 0.85 * _ease(x / 0.26)  # uçlarda üst üste binen şeritler tek ince çizgi kalsın
        light = _ease(x / 0.09)[None, :] * _ease(y / 0.08)[:, None]
        # İki maske de kutu kenarında etkisizdir: ne gölge ne ışık kesik bir kenar bırakır.
        self._keep = cv2.merge([np.round(255 * (1.0 - config.AUDIO_WAVE_SHADE * shade)).astype(np.uint8)] * 3)
        self._fade = cv2.merge([np.round(255 * light).astype(np.uint8)] * 3)
        self._taper = cv2.merge([np.tile(np.round(255 * taper).astype(np.uint8), (height, 1))] * 3)
        self._x = np.linspace(0.0, 1.0, max(width // 3, 16))

    def draw(self, frame):
        """Dalgayı karenin sol altına yerinde çizer; yalnızca wave_rect() kutusu değişir."""
        rect = wave_rect(frame.shape)
        if rect is None:
            return
        x, y, width, height = rect
        if self._size != (width, height):
            self._prepare(width, height)
        breath = 0.5 + 0.5 * math.sin(TAU * self._time / config.AUDIO_WAVE_BREATH_SECONDS)
        light = np.zeros((height, width, 3), np.uint8)
        center, thickness = (height - 1) / 2.0, max(1, round(config.UI_SCALE))
        for index, family in enumerate(FAMILIES):  # aileler ayrı katmanda: kesişimler toplanıp parlar
            layer = np.zeros_like(light)
            draw_family(layer, family, self._x, center, height, float(self.levels[index]),
                        self.loudness, self.flash, self._phase[index], self._spectrum, thickness)
            cv2.add(light, layer, dst=light)
        light = cv2.multiply(light, self._taper, scale=1.0 / 255.0)
        line = np.zeros_like(light)
        horizon = _HORIZON * (0.50 + 0.16 * breath + 0.30 * self.flash)
        draw_line(line, self._x, center, horizon, thickness)
        cv2.add(light, line, dst=light)
        halo = cv2.GaussianBlur(light, (0, 0), config.AUDIO_WAVE_GLOW_SIGMA)
        light = cv2.addWeighted(light, 1.0, halo, 1.5 + 0.6 * self.flash, 0.0)
        area = frame[y:y + height, x:x + width]
        shaded = cv2.multiply(area, self._keep, scale=1.0 / 255.0)
        cv2.add(shaded, cv2.multiply(light, self._fade, scale=1.0 / 255.0), dst=shaded)
        area[:] = shaded
