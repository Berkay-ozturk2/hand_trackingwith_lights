"""Sol alttaki neon ses dalgası ve ses debug yazısı: kamerasız, mikrofonsuz testler."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import config
import hud
import main
from audio import AudioState
from effects import AudioWaveVisualizer
from effects.audio_wave import wave_rect
from test_shortcut_bar import Windows, run_main

W, H = config.FRAME_WIDTH, config.FRAME_HEIGHT
SIZES = [(1920, 1080), (1280, 720), (640, 360), (320, 240)]


def loud(bass=0.0, mid=0.0, treble=0.0, beat_id=0, spectrum=()):
    return AudioState(max(bass, mid, treble), bass, mid, treble, False, beat_id, True, spectrum)


def played(audio, seconds=1.0):
    wave = AudioWaveVisualizer()
    for _ in range(round(seconds * 30)):
        wave.update(1 / 30, audio)
    return wave


def drawn_box(wave, value=0, size=(W, H)):
    """Düz zemine çizilen dalganın kutusu, float32."""
    frame = np.full((size[1], size[0], 3), value, np.uint8)
    wave.draw(frame)
    x, y, width, height = wave_rect(frame.shape)
    return frame[y:y + height, x:x + width].astype(np.float32)


def spread(box, columns=slice(None)):
    """Parlak piksellerin ufuk çizgisinden en büyük dikey uzaklığı."""
    rows = np.flatnonzero((box[:, columns].max(axis=2) > 90).any(axis=1))
    return np.abs(rows - (box.shape[0] - 1) / 2).max()


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("audio", [None, loud(1.0, 1.0, 1.0)])
def test_only_bottom_left_box_changes(size, audio):
    width, height = size
    frame = np.random.default_rng(3).integers(0, 256, (height, width, 3), dtype=np.uint8)
    before = frame.copy()
    played(audio).draw(frame)
    x, y, w, h = wave_rect(frame.shape)
    assert 0 <= x and x + w <= width and height // 2 < y + h <= height
    assert x + w <= 0.95 * width and w <= config.AUDIO_WAVE_SIZE[0] and h <= config.AUDIO_WAVE_SIZE[1]
    changed = (frame != before).any(axis=2)
    assert changed[y:y + h, x:x + w].any()
    changed[y:y + h, x:x + w] = False
    assert not changed.any()


def test_box_edges_are_seamless():
    """Gölge ve ışık kenarda sıfırlanır: açık ve koyu zeminde kutu sınırı görünmez."""
    for value in (0, 235):
        box = drawn_box(played(loud(1.0, 1.0, 1.0)), value)
        for edge in (box[0], box[-1], box[:, 0], box[:, -1]):
            assert np.abs(edge - value).max() <= 2


def test_tiny_frame_is_skipped():
    frame = np.full((30, 50, 3), 7, np.uint8)
    AudioWaveVisualizer().draw(frame)
    assert (frame == 7).all()


@pytest.mark.parametrize("audio", [None, AudioState(), AudioState(1.0, 1.0, 1.0, 1.0, True, 5, False)])
def test_silence_is_a_calm_flat_line(audio):
    box = drawn_box(played(audio))
    assert box.max() > 90  # çizgi görünüyor
    assert spread(box) <= 3  # düz
    assert box[box.shape[0] // 2 - 1:box.shape[0] // 2 + 1, box.shape[1] // 2].max() > 90


def test_idle_line_breathes_gently():
    wave, sums = AudioWaveVisualizer(), []
    for _ in range(round(config.AUDIO_WAVE_BREATH_SECONDS * 30)):
        wave.update(1 / 30, None)
        sums.append(drawn_box(wave).sum())
    assert 1.05 < max(sums) / min(sums) < 2.5


@pytest.mark.parametrize("band", ["bass", "mid", "treble"])
def test_each_band_raises_height_and_brightness(band):
    quiet = drawn_box(played(None))
    soft, strong = (drawn_box(played(loud(**{band: value}))) for value in (0.25, 1.0))
    assert spread(strong) > spread(soft) + 3 and spread(strong) > spread(quiet) + 8
    assert strong.sum() > 1.2 * soft.sum() and strong.sum() > 2 * quiet.sum()


def test_bands_have_their_own_colors():
    """Çizginin dışında kalan ışık: bas mor (kırmızı > yeşil), mid mavi, tiz camgöbeği-beyaz."""
    def tint(**bands):
        box = drawn_box(played(loud(**bands)))
        middle = box.shape[0] // 2
        box[middle - 4:middle + 4] = 0
        return box.sum(axis=(0, 1))

    blue, green, red = tint(bass=1.0)
    assert blue > red > green
    blue, green, red = tint(mid=1.0)
    assert blue > green > red
    blue, green, red = tint(treble=1.0)
    assert green > 0.8 * blue and red > 0.5 * blue


def test_ends_taper_to_a_thin_line():
    wave = played(loud(1.0, 1.0, 1.0))
    for _ in range(20):  # akışın her anında
        wave.update(1 / 30, loud(1.0, 1.0, 1.0))
        box = drawn_box(wave)
        width = box.shape[1]
        middle = spread(box, slice(width // 4, 3 * width // 4))
        for end in (slice(0, width // 12), slice(-(width // 12), None)):
            assert spread(box, end) <= 4 < middle
            assert box[:, end].mean() < 0.6 * box[:, width // 4:3 * width // 4].mean()


def test_background_is_shaded_on_bright_frame():
    box = drawn_box(played(None), 235)
    quarter = box.shape[0] // 3
    assert box[quarter, box.shape[1] // 2].max() < 100  # parlak zeminde neon için koyu gölge


def test_new_beat_flashes_smoothly_and_once():
    wave = played(loud(0.6, 0.4, 0.3, beat_id=4))
    assert wave.flash == 0.0  # ilk görülen sayaç vuruş sayılmaz
    before = drawn_box(wave).sum()
    trace = []
    for _ in range(45):  # aynı beat_id sürüyor: tek parlama
        wave.update(1 / 30, loud(0.6, 0.4, 0.3, beat_id=5))
        trace.append(wave.flash)
        if len(trace) == 2:
            assert drawn_box(wave).sum() > 1.1 * before
    peak = int(np.argmax(trace))
    assert 0.3 < trace[peak] <= 1.0 and peak <= 4
    assert all(a >= b for a, b in zip(trace[peak:], trace[peak + 1:])) and trace[-1] < 0.02


def test_levels_move_smoothly_and_wave_flows():
    wave = AudioWaveVisualizer()
    wave.update(1 / 30, loud(1.0))
    assert 0.0 < wave.levels[0] < 1.0
    wave = played(loud(0.8, 0.8, 0.8, spectrum=tuple(np.linspace(0, 1, config.AUDIO_SPECTRUM_BANDS))))
    first = drawn_box(wave)
    wave.update(1 / 30, loud(0.8, 0.8, 0.8))
    assert (first != drawn_box(wave)).any()
    for _ in range(60):
        wave.update(1 / 30, None)
    assert spread(drawn_box(wave)) <= 3  # ses kesilince çizgiye iner


# --- Debug yazısı ----------------------------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("Kulaklıklar", "Kulakliklar"),
    ("ıİşŞğĞüÜöÖçÇ", "iIsSgGuUoOcC"),
    ("Mikrofon Dizisi (Gürültü Önleyici)", "Mikrofon Dizisi (Gurultu Onleyici)"),
    ("", "-"),
])
@pytest.mark.parametrize("size", [(1280, 720), (640, 360)])
def test_audio_debug_is_ascii_and_above_the_wave(monkeypatch, name, expected, size):
    width, height = size
    texts, real = [], hud.put_text

    def spy(frame, text, origin, text_size, color, thickness=1):
        (w, h), base = cv2.getTextSize(text, hud.FONT, text_size * config.UI_SCALE, hud.px(thickness))
        texts.append((text, origin[0], origin[1] - h, origin[0] + w, origin[1] + base))
        real(frame, text, origin, text_size, color, thickness)

    monkeypatch.setattr(hud, "put_text", spy)
    for note in ("", "fallback"):
        audio = SimpleNamespace(source="SYS", device_name=name, rms=0.1234, note=note)
        frame = np.zeros((height, width, 3), np.uint8)
        hud.draw_audio_debug(frame, audio)
        text, x1, y1, x2, y2 = texts[-1]
        assert text.isascii() and "?" not in text and "RMS 0.1234" in text
        assert x1 >= 0 and y1 >= 0 and x2 <= width and y2 <= wave_rect(frame.shape)[1]
        if width == 1280:
            assert f"SYS: {expected}  RMS" in text


# --- Ana döngü --------------------------------------------------------------------------------------

def test_wave_is_preview_only_and_hidden_with_hud(monkeypatch):
    class Audio:
        status, source, device_name, rms, note = "ok", "SYS", "Kulaklık", 0.1, ""

        def start(self):
            pass

        def stop(self):
            pass

        def get_state(self):
            return loud(0.9, 0.9, 0.9)

    monkeypatch.setattr(main, "AudioReactiveAnalyzer", Audio)
    windows = Windows()
    # D: iskelet ve ses debug yazısı kapalı; M: ses açık; H: HUD gizli.
    sent, _, _ = run_main(monkeypatch, [ord("d"), 255, ord("m"), 255, 255, ord("h"), 255],
                          ["--virtual-cam"], windows)
    x, y, w, h = wave_rect((H, W, 3))
    visible = []
    for clean, shown in zip(sent, windows.images[main.WINDOW], strict=True):
        visible.append(bool((clean[y:y + h, x:x + w] != shown[y:y + h, x:x + w]).any()))
    assert visible == [False, False, False, True, True, True, False, False]


def test_old_meter_still_works():
    frame = np.zeros((H, W, 3), np.uint8)
    main.draw_audio_meter(frame, loud(0.5, 0.5, 0.5))
    assert frame.any()
