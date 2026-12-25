"""Ses durumunu ışık parlaklığı ve rengine eşler."""

from typing import NamedTuple

import numpy as np

import config


class AudioMod(NamedTuple):
    """Işık motoruna giden ses modülasyonu: parlaklık çarpanları ve isteğe bağlı renk."""

    base_mult: float = 1.0  # tüm kare (arka plan) için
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

    def set_style(self, name):
        """Adı verilen stile geçer (preset yükleme)."""
        if name != self.style_name:
            self.style = config.AUDIO_STYLES.index(name)
            self._flash = 0.0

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
