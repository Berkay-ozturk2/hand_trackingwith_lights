"""16 bantlı ses spektrumu ve kişi arkası katman (E): kamerasız ve mikrofonsuz testler."""
import cv2
import numpy as np
import pytest

import config
import hud
import main
from audio import AudioReactiveAnalyzer, AudioState
from detector import ControlState
from effects import BackAuraSystem, ButterflyParticleSystem, LightOrbSystem
from lighting import VirtualLightingEngine

W, H, S = config.FRAME_WIDTH, config.FRAME_HEIGHT, config.MASK_SCALE
RATE, BLOCK, DT = 44100, 1024, 1 / 30
MODES = ["AURA", "SPECTRUM", "WAVE"]


# --- audio.py ------------------------------------------------------------------------------------

def analyze(frequencies, blocks=30, amplitude=0.3):
    analyzer = AudioReactiveAnalyzer()
    t = np.arange(blocks * BLOCK) / RATE
    signal = sum(amplitude * np.sin(2 * np.pi * f * t) for f in frequencies).astype(np.float32)
    for i in range(blocks):
        analyzer.feed_samples(signal[i * BLOCK:(i + 1) * BLOCK], RATE)
    return analyzer.get_state()


def band_of(frequency):
    low, high = config.AUDIO_SPECTRUM_RANGE
    return int(np.log(frequency / low) / np.log(high / low) * config.AUDIO_SPECTRUM_BANDS)


@pytest.mark.parametrize("frequency", [90, 440, 1500, 6000])
def test_spectrum_peaks_at_the_played_frequency(frequency):
    spectrum = analyze([frequency]).spectrum
    assert len(spectrum) == 16
    assert all(0.0 <= v <= 1.0 for v in spectrum)
    band = band_of(frequency)
    # FFT kutuları ~43 Hz: pes bantlar dardır, sınırdaki ton komşu bantla eşitlenebilir.
    assert abs(int(np.argmax(spectrum)) - band) <= 1 and spectrum[band] > 0.9
    far = [v for i, v in enumerate(spectrum) if abs(i - band) > 4]
    assert max(far) < 0.1


def test_spectrum_shows_two_tones_with_a_gap():
    spectrum = analyze([90, 6000]).spectrum
    assert spectrum[band_of(90)] > 0.8 and spectrum[band_of(6000)] > 0.8
    assert max(spectrum[7:12]) < 0.1


def test_spectrum_is_empty_by_default_and_zero_in_silence():
    assert AudioState().spectrum == ()
    assert AudioState(0.1, 0.2, 0.3, 0.4, True, 5, True).spectrum == ()  # eski kullanım
    silent = analyze([440], amplitude=0.0)
    assert silent.available and silent.spectrum == (0.0,) * 16


def test_spectrum_uses_a_single_fft(monkeypatch):
    calls, real = [], np.fft.rfft
    monkeypatch.setattr(np.fft, "rfft", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    analyze([440], blocks=5)
    assert len(calls) == 5


# --- BackAuraSystem ------------------------------------------------------------------------------

def person_mask(hard=False):
    mask = np.zeros((H // S, W // S), np.float32)
    cv2.circle(mask, (160, 70), 24, 1.0, -1)
    cv2.ellipse(mask, (160, 180), (70, 75), 0, 180, 360, 1.0, -1)
    return mask if hard else cv2.GaussianBlur(mask, (5, 5), 0)


def loud(beat_id=0):
    return AudioState(0.9, 0.9, 0.8, 0.9, False, beat_id, True, (0.9,) * 16)


def scene():
    return np.random.default_rng(1).integers(0, 200, (H, W, 3), dtype=np.uint8)


def settled(control, mask, audio=None, frames=60):
    aura = BackAuraSystem()
    for _ in range(frames):
        aura.update(DT, control, mask, audio)
    return aura


def drawn(aura, mask):
    before = scene()
    after = before.copy()
    aura.draw(after, mask)
    return before, after


@pytest.mark.parametrize("hard", [True, False])
@pytest.mark.parametrize("mode", MODES)
def test_background_is_lit_and_person_is_untouched(mode, hard):
    mask, control = person_mask(hard), ControlState(mode_index=2, back_aura=mode)
    aura = settled(control, mask, loud(1))
    for _ in range(4):  # halka tam kişinin sınırından geçerken
        aura.update(DT, control, mask, loud(2))
    before, after = drawn(aura, mask)
    inside = np.repeat(np.repeat(mask == 1.0, S, axis=0), S, axis=1)
    assert inside.sum() > 50000
    np.testing.assert_array_equal(after[inside], before[inside])
    outside = np.repeat(np.repeat(mask == 0.0, S, axis=0), S, axis=1)
    gain = after.astype(int) - before
    assert gain.min() >= 0  # yalnızca ışık ekler
    assert gain[outside].mean() > 3


@pytest.mark.parametrize("mode", MODES)
def test_idle_halo_breathes_and_sound_makes_it_stronger(mode):
    mask, control = person_mask(), ControlState(mode_index=2, back_aura=mode)

    def light(aura):
        before, after = drawn(aura, mask)
        return float((after.astype(int) - before).mean())

    aura, idle = settled(control, mask), []
    for _ in range(8):
        for _ in range(17):
            aura.update(DT, control, mask, None)
        idle.append(light(aura))
    assert min(idle) > 0.5  # ses kapalıyken de görünür
    assert max(idle) > 1.05 * min(idle)  # nefes alır
    assert light(settled(control, mask, loud())) > 1.5 * max(idle)


def test_spectrum_bars_follow_their_bands_symmetrically():
    mask, control = person_mask(), ControlState(back_aura="SPECTRUM")
    bars = []
    for band in (0, 15):
        values = [0.0] * 16
        values[band] = 1.0
        aura = settled(control, mask, AudioState(0.5, available=True, spectrum=tuple(values)))
        bars.append(aura._draw_bars(mask.shape).sum(axis=2))
    top, side = bars
    cx = int(round(aura.center[0]))
    assert top[:40, cx - 25:cx + 25].sum() > 1.5 * side[:40, cx - 25:cx + 25].sum()
    assert side[60:, :].sum() > 1.2 * top[60:, :].sum()
    left, right = side[:, :cx].sum(), side[:, cx + 1:].sum()
    assert left == pytest.approx(right, rel=0.05)


def test_spectrum_falls_back_to_three_bands():
    mask, control = person_mask(), ControlState(back_aura="SPECTRUM")
    aura = settled(control, mask, AudioState(0.5, bass=1.0, mid=0.0, treble=0.0, available=True))
    values = aura._drive[3:]
    assert values[0] > 0.9 and values[-1] < 0.05


def test_same_beat_id_triggers_one_ring():
    mask, control = person_mask(), ControlState(back_aura="AURA")
    aura = settled(control, mask, loud(4), frames=3)
    assert aura.rings == []  # açılıştaki sayaç vuruş sayılmaz
    for _ in range(5):
        aura.update(DT, control, mask, loud(5))
    assert len(aura.rings) == 1
    aura.update(DT, control, mask, loud(6))
    assert len(aura.rings) == 2
    for _ in range(40):
        aura.update(DT, control, mask, loud(6))
    assert aura.rings == []  # sönen halkalar temizlenir
    aura.update(DT, control, mask, AudioState())  # ses kesildi, sayaç 0 göründü
    aura.update(DT, control, mask, loud(6))
    assert aura.rings == []


@pytest.mark.parametrize("mode", MODES)
def test_missing_mask_or_person_draws_nothing(mode):
    control = ControlState(back_aura=mode)
    aura = settled(control, person_mask(), loud())
    for mask in (None, np.zeros((H // S, W // S), np.float32)):
        aura.update(DT, control, mask, loud(9))
        before, after = drawn(aura, mask)
        np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize("mode", MODES)
def test_lights_off_fades_the_layer_out(mode):
    mask, control = person_mask(), ControlState(back_aura=mode)
    aura = settled(control, mask, loud())
    control.lights_off = True
    aura.update(DT, control, mask, loud())
    assert 0.5 < aura.levels[mode] < 1.0  # bir anda kesilmez
    for _ in range(60):
        aura.update(DT, control, mask, loud())
    assert not aura.active
    before, after = drawn(aura, mask)
    np.testing.assert_array_equal(after, before)


def test_wave_spans_the_frame_and_thins_out_at_both_ends():
    mask, control = person_mask(), ControlState(back_aura="WAVE")
    aura = settled(control, mask, loud())
    frame = np.zeros((H, W, 3), np.uint8)
    aura.draw(frame, mask)
    lit = frame.max(axis=2) > 100
    middle = round(float(aura.center[1]) * S)

    def spread(x1, x2):
        rows = np.flatnonzero(lit[:, x1:x2].any(axis=1))
        return np.abs(rows - middle).max()

    assert lit[:, :4].any() and lit[:, -4:].any()  # çizgi iki kenara da ulaşır
    assert spread(0, 30) < 14 and spread(W - 30, W) < 14
    assert max(spread(200, 480), spread(800, 1080)) > 45


def test_wave_follows_the_person_height():
    control, rows = ControlState(back_aura="WAVE"), []
    for y in (60, 110):
        mask = np.zeros((H // S, W // S), np.float32)
        cv2.circle(mask, (160, y), 40, 1.0, -1)
        frame = np.zeros((H, W, 3), np.uint8)
        settled(control, mask).draw(frame, mask)
        rows.append(int(np.argmax(frame[:, :20].sum(axis=(1, 2)))))
    assert rows == [pytest.approx(60 * S, abs=6), pytest.approx(110 * S, abs=6)]


def test_wave_flashes_on_a_new_beat():
    mask, control = person_mask(), ControlState(back_aura="WAVE")
    aura = settled(control, mask, loud(3))
    before, after = drawn(aura, mask)
    steady = (after.astype(int) - before).sum()
    aura.update(DT, control, mask, loud(4))
    before, after = drawn(aura, mask)
    assert (after.astype(int) - before).sum() > 1.1 * steady


@pytest.mark.parametrize("mode", MODES)
def test_lantern_dims_the_layer_to_nothing(mode):
    mask, control = person_mask(), ControlState(back_aura=mode)
    aura = settled(control, mask, loud())
    gains = []
    for lantern in (0.0, 0.5, 1.0):
        frame = np.zeros((H, W, 3), np.uint8)
        aura.draw(frame, mask, lantern)
        gains.append(int(frame.sum()))
    assert gains[0] > 1.6 * gains[1] > 0 and gains[2] == 0


def test_scene_passes_the_lantern_level(monkeypatch):
    engine = VirtualLightingEngine()
    monkeypatch.setattr(engine, "apply", lambda frame, *_: frame.copy())
    mask, control = person_mask(), ControlState(back_aura="WAVE")
    aura, black = settled(control, mask, loud()), np.zeros((H, W, 3), np.uint8)
    for level in (0.0, 1.0):
        engine.lantern_level = level
        output = main.render_scene(engine, LightOrbSystem(), ButterflyParticleSystem(), black, control,
                                   [], DT, mask, audio_state=loud(), back_aura=aura)
        assert output.any() == (level == 0.0)


# --- Sahne sırası, tuş ve HUD --------------------------------------------------------------------

@pytest.mark.parametrize("orb_mode", [True, False])
def test_layer_is_drawn_after_lighting_and_before_foreground(orb_mode):
    order = []

    class Stub:
        status, light_source, lantern_level = "", None, 0.0

        def __init__(self, name):
            self.name = name

        def update(self, *_):
            pass

        def draw(self, *_):
            order.append(self.name)

        def apply(self, frame, *_):
            order.append("engine")
            return frame.copy()

    main.render_scene(Stub("engine"), Stub("orb"), Stub("butterflies"), np.zeros((H, W, 3), np.uint8),
                      ControlState(orb_mode=orb_mode, back_aura="AURA"), [], DT, person_mask(),
                      back_aura=Stub("aura"))
    assert order == ["engine", "aura", "butterflies", "orb"]


def test_key_cycles_modes():
    control = ControlState()
    assert control.back_aura == "OFF"
    assert [control.cycle_back_aura() for _ in range(4)] == ["AURA", "SPECTRUM", "WAVE", "OFF"]


@pytest.mark.parametrize("orb_mode", [True, False])
def test_help_and_badge_are_ascii(monkeypatch, orb_mode):
    title, gestures, keys_title, keys = hud.help_lines(orb_mode)
    assert any(line.startswith("E: back aura") and "WAVE" in line for line in keys)
    assert "".join((title, keys_title, *gestures, *keys)).isascii()
    for mode in config.BACK_AURA_MODES:
        texts = []
        monkeypatch.setattr(hud, "put_text", lambda frame, text, *rest: texts.append(text))
        hud.draw_hud(np.zeros((H, W, 3), np.uint8), 30.0,
                     ControlState(orb_mode=orb_mode, back_aura=mode))
        joined = " ".join(texts)
        assert joined.isascii()
        assert [m for m in MODES if m in joined] == ([] if mode == "OFF" else [mode])
