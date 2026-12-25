"""Çift renkli kenar ışığı (G) ve arka plan bulanıklığı (F): kamerasız testler."""
import cv2
import numpy as np
import pytest

import config
import hud
from detector import ControlState
from lighting import VirtualLightingEngine, custom_mode

W, H = config.FRAME_WIDTH, config.FRAME_HEIGHT
S = config.MASK_SCALE
CINEMA = next(i for i, m in enumerate(config.MODES) if m.name == "Cinema Night")
X1, X2, Y1 = 480, 800, 200  # kişi dikdörtgeni; altta kareden çıkar
FRAMES = 50  # EMA geçişleri otursun


def person_mask():
    mask = np.zeros((H // S, W // S), np.float32)
    mask[Y1 // S:, X1 // S:X2 // S] = 1.0
    return cv2.GaussianBlur(mask, (config.MASK_BLUR, config.MASK_BLUR), 0)


def run(engine, frame, control, mask, frames=FRAMES):
    for _ in range(frames):
        out = engine.apply(frame, control, mask)
    return out


def edges(out):
    """Kişinin sol ve sağ kenar şeritlerinin ortalama (B, G, R) değeri."""
    rows = slice(350, 550)
    left = out[rows, X1:X1 + 12].reshape(-1, 3).mean(axis=0)
    right = out[rows, X2 - 12:X2].reshape(-1, 3).mean(axis=0)
    return left, right


# --- Çift renkli kenar ışığı ---------------------------------------------------------------------

def assert_cool_left_warm_right(out):
    """Kişinin içi bu modda mavimsidir; sağ kenar buna rağmen kırmızı baskın olmalı."""
    left, right = edges(out)
    inside = out[350:550, 600:680].reshape(-1, 3).mean(axis=0)
    assert inside[0] >= inside[2]
    assert left[0] > left[2] + 8  # sol: soğuk mavi
    assert right[2] > right[0] + 4  # sağ: sıcak kehribar
    assert (left - inside)[0] > 2 * (left - inside)[2]
    assert (right - inside)[2] > 2 * (right - inside)[0]


def test_split_rim_colors_each_side_and_g_restores_single_color():
    engine, frame, mask = VirtualLightingEngine(), np.full((H, W, 3), 60, np.uint8), person_mask()
    control = ControlState(mode_index=CINEMA)
    assert control.split_rim  # açılışta açık
    assert_cool_left_warm_right(run(engine, frame, control, mask))

    control.split_rim = False
    left, right = edges(run(engine, frame, control, mask))
    np.testing.assert_allclose(left, right, atol=1.5)
    assert left[0] > left[2] + 8  # iki kenar da modun kendi rengi


def test_top_edge_blends_both_colors():
    engine, mask = VirtualLightingEngine(), person_mask()
    edge, left, right = (engine._build_grid(W, H), engine._prepare_person(mask))[1]
    np.testing.assert_allclose(left + right, edge, atol=1e-6)
    assert left.min() >= 0.0 and right.min() >= -1e-6
    row, column = Y1 // S + 1, (X1 + X2) // 2 // S
    assert edge[row, column] > 0.1
    assert left[row, column] == pytest.approx(right[row, column], rel=0.05)


def test_split_rim_toggle_is_gradual():
    engine, frame, mask = VirtualLightingEngine(), np.full((H, W, 3), 60, np.uint8), person_mask()
    control = ControlState(mode_index=CINEMA)
    _, before = edges(run(engine, frame, control, mask))
    control.split_rim = False
    _, first = edges(engine.apply(frame, control, mask))
    _, after = edges(run(engine, frame, control, mask))
    assert abs(first - before).max() < 0.35 * abs(after - before).max()


def test_mode_without_second_color_ignores_split():
    mode = config.LightMode("Old", 0.5, (1.0, 1.0, 1.0), 0.2, (10, 20, 30))
    assert mode.rim_right is None  # beş alanlı eski kullanım geçerli
    frame, mask = np.full((H, W, 3), 60, np.uint8), person_mask()
    assert config.MODES[0].rim_right is None
    outputs = [run(VirtualLightingEngine(), frame, ControlState(split_rim=split), mask, 5)
               for split in (True, False)]
    np.testing.assert_array_equal(*outputs)


def test_split_rim_works_inside_region():
    engine, frame, mask = VirtualLightingEngine(), np.full((H, W, 3), 60, np.uint8), person_mask()
    region = config.RegionState(id=1, bbox=(300, 100, 1000, 700), mode=config.MODES[CINEMA])
    assert_cool_left_warm_right(run(engine, frame, ControlState(regions=[region]), mask))


def test_custom_mode_derives_a_different_second_color():
    mode = custom_mode((255, 0, 0))
    assert mode.rim == (0, 0, 255)
    assert np.argmax(mode.rim_right) != 2 and max(mode.rim_right) == 255
    gray = custom_mode((200, 200, 200))
    assert gray.rim_right == gray.rim  # renksiz seçimde uydurma ton yok


# --- Arka plan bulanıklığı -----------------------------------------------------------------------

def noise_frame():
    return np.random.default_rng(3).integers(0, 256, (H, W, 3), dtype=np.uint8)


def detail(image):
    return cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()


@pytest.mark.parametrize("level", ["SOFT", "STRONG"])
def test_background_is_blurred_and_person_stays_sharp(level):
    frame, mask = noise_frame(), person_mask()
    plain = run(VirtualLightingEngine(), frame, ControlState(), mask)
    out = run(VirtualLightingEngine(), frame, ControlState(bokeh=level), mask)
    background = (slice(100, 600), slice(50, 400))
    assert detail(out[background]) < 0.02 * detail(plain[background])
    inside = (slice(Y1 + 24, H), slice(X1 + 24, X2 - 24))
    np.testing.assert_array_equal(out[inside], plain[inside])


def test_strong_blurs_wider_than_soft():
    frame = np.zeros((H, W, 3), np.uint8)
    frame[:, 200:] = 200
    widths = []
    for level in ("SOFT", "STRONG"):
        row = run(VirtualLightingEngine(), frame, ControlState(bokeh=level), person_mask())[300, :400, 1]
        widths.append(int(((row > 20) & (row < 170)).sum()))
    assert 0 < widths[0] < widths[1]


@pytest.mark.parametrize("level", ["SOFT", "STRONG"])
def test_person_color_does_not_leak_into_background(level):
    frame, mask = np.full((H, W, 3), 60, np.uint8), person_mask()
    frame[Y1:, X1:X2] = (0, 0, 255)  # kırmızı kişi, gri arka plan
    out = run(VirtualLightingEngine(), frame, ControlState(bokeh=level), mask).astype(int)
    outside = np.concatenate((out[250:, X1 - 80:X1 - 12], out[250:, X2 + 12:X2 + 80]), axis=1)
    assert (outside[..., 2] - outside[..., 0]).max() <= 4

    # Aynı yerde düz bulanıklık belirgin hale üretirdi: test gerçekten ayırt ediyor.
    naive = cv2.GaussianBlur(frame, (0, 0), config.BACKGROUND_BLUR[level]).astype(int)
    assert (naive[250:, X1 - 80:X1 - 12, 2] - naive[250:, X1 - 80:X1 - 12, 0]).max() > 25


def test_blur_fades_in_and_out_and_off_is_unchanged():
    frame, mask, control = noise_frame(), person_mask(), ControlState()
    engine, reference = VirtualLightingEngine(), VirtualLightingEngine()
    assert control.bokeh == "OFF"
    plain = run(reference, frame, control, mask)
    np.testing.assert_array_equal(run(engine, frame, control, mask), plain)

    area = (slice(100, 600), slice(50, 400))
    control.bokeh = "SOFT"
    first = detail(engine.apply(frame, control, mask)[area])
    settled = detail(run(engine, frame, control, mask)[area])
    assert settled < first and first > 0.3 * detail(plain[area])
    control.bokeh = "OFF"
    np.testing.assert_array_equal(run(engine, frame, control, mask), plain)
    assert engine.blur_sigma == 0.0


def test_mask_covering_whole_frame_has_no_artifacts():
    frame = np.full((H, W, 3), 120, np.uint8)
    mask = np.ones((H // S, W // S), np.float32)
    mask[90, 160] = 0.0  # tek piksellik delik: çevresinde hiç arka plan yok
    plain = run(VirtualLightingEngine(), frame, ControlState(), mask, 40)
    out = run(VirtualLightingEngine(), frame, ControlState(bokeh="STRONG"), mask, 40)
    assert abs(out.astype(int) - plain.astype(int)).max() <= 12


@pytest.mark.parametrize("level", list(config.BACKGROUND_BLUR))
@pytest.mark.parametrize("split", [True, False])
def test_missing_person_mask_disables_both(level, split):
    frame = noise_frame()
    control = ControlState(mode_index=CINEMA, bokeh=level, split_rim=split)
    out = run(VirtualLightingEngine(), frame, control, None, 5)
    plain = run(VirtualLightingEngine(), frame, ControlState(mode_index=CINEMA), None, 5)
    assert out.shape == (H, W, 3) and out.dtype == np.uint8
    np.testing.assert_array_equal(out, plain)


# --- Tuşlar ve HUD -------------------------------------------------------------------------------

def test_bokeh_key_cycles_levels():
    control = ControlState()
    assert [control.cycle_bokeh() for _ in range(3)] == ["SOFT", "STRONG", "OFF"]


@pytest.mark.parametrize("orb_mode", [True, False])
def test_help_lists_both_keys_in_ascii(orb_mode):
    title, gestures, keys_title, keys = hud.help_lines(orb_mode)
    text = "   ".join(keys)
    assert "F: background blur" in text and "G: two-color rim" in text
    assert "".join((title, keys_title, *gestures, *keys)).isascii()


@pytest.mark.parametrize("level", list(config.BACKGROUND_BLUR))
def test_hud_badge_only_when_blur_is_on(monkeypatch, level):
    texts, real = [], hud.put_text
    monkeypatch.setattr(hud, "put_text",
                        lambda frame, text, *rest: (texts.append(text), real(frame, text, *rest))[1])
    hud.draw_hud(np.zeros((H, W, 3), np.uint8), 30.0, ControlState(bokeh=level, split_rim=False))
    joined = " ".join(texts)
    assert joined.isascii()
    assert (f"BOKEH: {level}" in joined) == (level != "OFF")
    assert ("BOKEH" in joined) == (level != "OFF")
