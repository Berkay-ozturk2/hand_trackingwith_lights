"""Faz 3 testleri: AppConfig, BeatTracker, smoothstep, VisualEffect/FrameContext ve Spectral Flux vuruş algılama."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import cli
import config
from app_config import AppConfig
from audio import AudioReactiveAnalyzer, AudioState
from detector import ControlState
from effects import BeatTracker, FrameContext, VisualEffect, exp_alpha, smoothstep

RATE = 44100
BLOCK = 1024


# --- AppConfig -------------------------------------------------------------------------------------

def test_app_config_from_env_and_scaling_are_isolated():
    before = (config.FRAME_WIDTH, config.FRAME_HEIGHT, config.UI_SCALE)
    cfg = AppConfig.from_env({"KAMERA_WIDTH": "1920", "KAMERA_HEIGHT": "1080", "KAMERA_AUDIO_SOURCE": "mic"})
    assert cfg.frame_size == (1920, 1080)
    assert cfg.ui_scale == pytest.approx(1.5)
    assert cfg.px(100.0) == pytest.approx(150.0)
    assert cfg.audio.source == "MIC"

    down = cfg.scaled(1280, 720)
    assert down.frame_size == (1280, 720)
    assert down.ui_scale == pytest.approx(1.0)
    assert down.audio.source == "MIC"
    assert (config.FRAME_WIDTH, config.FRAME_HEIGHT, config.UI_SCALE) == before  # global config değişmedi


def test_app_config_from_args_and_immutability():
    args = cli.parse_args(["--camera", "3", "--resolution", "1080p", "--audio-source", "mic", "--virtual-cam"])
    cfg = AppConfig.from_args(args, env={})
    assert cfg.camera.camera_index == 3
    assert cfg.frame_size == (1920, 1080)
    assert cfg.camera.virtual_cam_enabled is True
    assert cfg.audio.source == "MIC"
    with pytest.raises(FrozenInstanceError):
        cfg.camera = cfg.camera  # type: ignore[misc]


# --- BeatTracker, smoothstep, FrameContext & VisualEffect ------------------------------------------

def test_beat_tracker_ignores_first_frame_and_resets_on_silence():
    tracker = BeatTracker()
    assert not tracker.consume(None)
    assert not tracker.consume(AudioState(available=False, beat_id=5))
    # İlk geçerli kare referans olur, sahte vuruş üretmez.
    assert not tracker.consume(AudioState(available=True, beat_id=5))
    assert not tracker.consume(AudioState(available=True, beat_id=5))
    assert tracker.consume(AudioState(available=True, beat_id=6))
    assert not tracker.consume(AudioState(available=True, beat_id=6))
    # Ses kesilip geri geldiğinde eski sayaçtan sahte vuruş çıkmaz.
    assert not tracker.consume(AudioState(available=False, beat_id=6))
    assert not tracker.consume(AudioState(available=True, beat_id=9))
    assert tracker.consume(AudioState(available=True, beat_id=10))


def test_smoothstep_and_exp_alpha():
    assert smoothstep(-0.5) == 0.0
    assert smoothstep(0.0) == 0.0
    assert smoothstep(0.5) == pytest.approx(0.5)
    assert smoothstep(1.5) == 1.0
    arr = smoothstep(np.array([-1.0, 0.0, 0.5, 1.0, 2.0], np.float32))
    np.testing.assert_allclose(arr, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-6)
    assert 0.0 < exp_alpha(1 / 30, 0.1) < 1.0


def test_frame_context_and_visual_effect_protocol():
    class DummyEffect:
        @property
        def light_source(self):
            return None

        def update_frame(self, ctx: FrameContext) -> None:
            self.last_dt = ctx.dt

        def draw_frame(self, frame: np.ndarray, ctx: FrameContext) -> None:
            frame[0, 0] = 255

    effect = DummyEffect()
    assert isinstance(effect, VisualEffect)
    ctx = FrameContext(dt=1 / 30, frame_size=(64, 48), control=ControlState())
    frame = np.zeros((48, 64, 3), np.uint8)
    effect.update_frame(ctx)
    effect.draw_frame(frame, ctx)
    assert effect.last_dt == pytest.approx(1 / 30)
    assert frame[0, 0, 0] == 255


# --- Spectral Flux onset detection -----------------------------------------------------------------

def test_spectral_flux_rejects_steady_sustained_bass_pad():
    """Sürekli sabit bas tonunda ilk açılış dışında sahte vuruş üretilmez."""
    t = np.arange(RATE * 3) / RATE
    signal = (0.4 * np.sin(2 * np.pi * 80.0 * t)).astype(np.float32)
    analyzer = AudioReactiveAnalyzer(noise_floor=0.005)
    beats = [
        i for i in range(len(signal) // BLOCK)
        if analyzer.feed_samples(signal[i * BLOCK:(i + 1) * BLOCK], RATE)
    ]
    # Blok 0 sessizlikten ilk çıkış olabilir; sonraki 120+ blokta sahte vuruş olmamalı.
    assert [b for b in beats if b > 0] == []


def test_spectral_flux_detects_kicks_over_steady_pad():
    """Sürekli bir bas pad'in üstündeki 6 adet 120 BPM kick darbesini eksiksiz yakalar."""
    t = np.arange(RATE * 3) / RATE
    signal = (0.15 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    expected = [0.25 + k * 0.5 for k in range(6)]
    for onset in expected:
        s0 = int(onset * RATE)
        kt = np.arange(int(0.08 * RATE)) / RATE
        signal[s0:s0 + len(kt)] += (0.7 * np.sin(2 * np.pi * 65.0 * kt) * np.exp(-kt / 0.025)).astype(np.float32)

    analyzer = AudioReactiveAnalyzer(noise_floor=0.005)
    beat_times = [
        i * BLOCK / RATE
        for i in range(len(signal) // BLOCK)
        if analyzer.feed_samples(signal[i * BLOCK:(i + 1) * BLOCK], RATE)
    ]
    # İlk blok (pad açılışı) hariç her kick darbesi ±50 ms içinde yakalanmalı.
    kick_beats = [bt for bt in beat_times if bt >= 0.15]
    assert len(kick_beats) == len(expected)
    for got, want in zip(kick_beats, expected):
        assert abs(got - want) <= 0.05


def test_spectral_flux_detects_sharp_mid_snare_transients():
    """Sub-bas olmadan yalnızca keskin mid/trampet darbelerinde de vuruş algılar."""
    signal = np.zeros(RATE * 3, np.float32)
    expected = [0.4 + k * 0.5 for k in range(5)]
    for onset in expected:
        s0 = int(onset * RATE)
        kt = np.arange(int(0.05 * RATE)) / RATE
        burst = (0.5 * np.sin(2 * np.pi * 600.0 * kt)
                 + 0.4 * np.sin(2 * np.pi * 1200.0 * kt)) * np.exp(-kt / 0.015)
        signal[s0:s0 + len(kt)] += burst.astype(np.float32)

    analyzer = AudioReactiveAnalyzer(noise_floor=0.005)
    beat_times = [
        i * BLOCK / RATE
        for i in range(len(signal) // BLOCK)
        if analyzer.feed_samples(signal[i * BLOCK:(i + 1) * BLOCK], RATE)
    ]
    assert len(beat_times) == len(expected)
    for got, want in zip(beat_times, expected):
        assert abs(got - want) <= 0.05
