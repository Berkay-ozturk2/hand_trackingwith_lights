"""Yardım penceresi: Pillow çizimi, emojiler, yedek yol ve pencerelerin açılış boyutu. Kamerasız testler."""
import subprocess
import sys

import cv2
import numpy as np
import pytest

import hud
import main
from conftest import ROOT
from test_shortcut_bar import Windows, run_main

MODES = [False, True]
SIZES = [(520, 560), (560, 640), (380, 420), (780, 840), (900, 1000), (700, 300), (260, 700)]


@pytest.fixture
def pillow_fonts():
    fonts = hud._help_fonts(20)
    if fonts is None:
        pytest.skip("Pillow veya Segoe UI yok")
    return fonts


def gestures(orb_mode):
    return [entry for row in hud.help_entries(orb_mode)[1] for entry in row]


# --- İçerik -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("orb_mode", MODES)
def test_every_gesture_has_an_emoji_and_help_lines_stay_ascii(orb_mode):
    title, lines, keys_title, keys = hud.help_lines(orb_mode)
    assert " ".join((title, *lines, keys_title, *keys)).isascii()
    entries = gestures(orb_mode)
    assert "   ".join(text for _, text in entries) == "   ".join(lines)
    for emoji, text in entries:
        assert len(emoji) == 1 and ord(emoji) > 0x2600
        assert text.isascii()


@pytest.mark.parametrize("orb_mode", MODES)
def test_key_entries_keep_every_key(orb_mode):
    rows = hud.help_entries(orb_mode)[3]
    assert ["   ".join(f"{key} {text}" if text.startswith(("on ", "while")) else f"{key}: {text}"
                       for key, text in row) for row in rows] == hud.help_lines(orb_mode)[3]
    names = [key for row in rows for key, _ in row]
    assert {"F1-F5", "Shift+F1-F5", "M", "K/?", "ESC"} <= set(names)
    assert not any(" " in name for name in names)


def test_emojis_exist_in_the_font_and_are_visible(pillow_fonts):
    emoji_font = pillow_fonts[3]
    missing = bytes(emoji_font.getmask("\uffff"))  # fontta olmayan karakterin boş kutusu
    for emoji in {emoji for orb_mode in MODES for emoji, _ in gestures(orb_mode)}:
        image = hud.Image.new("RGB", (60, 60), hud.HELP_BACK)
        hud.ImageDraw.Draw(image).text((10, 45), emoji, hud.HELP_ACCENT, emoji_font, "ls", embedded_color=True)
        ink = np.abs(np.asarray(image).astype(int) - hud.HELP_BACK).max(axis=2) > 60
        assert ink.sum() > 80, emoji
        assert bytes(emoji_font.getmask(emoji)) != missing, emoji


# --- Çizim ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("orb_mode", MODES)
def test_pillow_drawing_fits(pillow_fonts, monkeypatch, size, orb_mode):
    def no_cv2_text(*_):
        raise AssertionError("cv2 yedek yolu kullanıldı")

    monkeypatch.setattr(hud, "put_text", no_cv2_text)
    image = hud.render_help_window(orb_mode, size)
    assert image.shape == (size[1], size[0], 3) and image.dtype == np.uint8
    assert image.flags.c_contiguous
    ink = np.abs(image.astype(int) - hud.HELP_BACK[::-1]).max(axis=2) > 20
    assert ink.any()
    assert not (ink[:2].any() or ink[-2:].any() or ink[:, :2].any() or ink[:, -2:].any())  # kenara değmez
    assert (image.max(axis=2) > 200).sum() > 200  # yazı soluk değil


@pytest.mark.parametrize("orb_mode", MODES)
@pytest.mark.parametrize("size", SIZES)
def test_layout_keeps_every_entry_inside_without_overlap(pillow_fonts, orb_mode, size):
    entries = hud.help_entries(orb_mode)
    for half in range(52, 7, -1):
        fonts = hud._help_fonts(half / 2)
        items = hud._help_layout(entries, size, half / 2, fonts)
        if items:
            break
    texts = [(mark, text) for kind, mark, text, *_ in items if kind != "title"]
    assert texts == [entry for rows in (entries[1], entries[3]) for row in rows for entry in row]
    previous_row, previous_end = 0, 0
    for kind, _, text, x, middle, lead in items:
        if kind == "title":
            continue
        assert middle >= previous_row
        assert x > previous_end or middle > previous_row
        previous_row, previous_end = middle, x + lead + 0.5 * half / 2 + fonts[0].getlength(text)
        assert previous_end <= size[0] and middle < size[1]


def test_tiny_windows_do_not_crash():
    for size in ((1, 1), (40, 20), (3, 600), (600, 3)):
        assert hud.render_help_window(True, size).shape == (size[1], size[0], 3)


@pytest.mark.parametrize("missing", ["pillow", "font"])
@pytest.mark.parametrize("orb_mode", MODES)
def test_falls_back_to_cv2_text(monkeypatch, missing, orb_mode):
    if missing == "pillow":
        monkeypatch.setattr(hud, "ImageFont", None)
    else:
        monkeypatch.setattr(hud, "_help_font", lambda *_: None)
    drawn, original = [], hud.put_text
    monkeypatch.setattr(hud, "put_text", lambda frame, text, *rest: (drawn.append(text),
                                                                     original(frame, text, *rest)))
    for width, height in ((560, 640), (380, 420)):
        drawn.clear()
        image = hud.render_help_window(orb_mode, (width, height))
        assert image.shape == (height, width, 3) and image.dtype == np.uint8
        title, lines, keys_title, keys = hud.help_lines(orb_mode)
        assert drawn == [title, *lines, keys_title, *keys]


# --- Pencere boyutu ve DPI --------------------------------------------------------------------------

@pytest.mark.parametrize("screen", [(1.0, 1920, 1040), (1.25, 1920, 1020), (1.5, 2560, 1530), (1.5, 1366, 700),
                                    (1.0, 1024, 600)])
def test_first_window_sizes_fit_the_screen(monkeypatch, screen):
    scale, width, height = screen
    monkeypatch.setattr(main, "screen_info", lambda: screen)
    for image_width, image_height in ((1280, 758), (1920, 1137)):  # 720p ve 1080p, şeritli
        w, h = main.first_size(main.PREVIEW_WIDTH, main.PREVIEW_WIDTH * image_height / image_width,
                               image_width)
        assert w <= width and h <= height - 40
        assert w <= image_width  # görüntü büyütülüp bulanıklaşmaz
        assert w / h == pytest.approx(image_width / image_height, abs=0.01)
    w, h = main.first_size(*main.HELP_SIZE)
    assert w <= width and h <= height - 40
    if height > 1000:
        assert (w, h) == (round(520 * scale), round(560 * scale))  # yazı ekran ölçeğiyle büyür


def test_h_key_keeps_window_width_on_a_scaled_small_screen(monkeypatch):
    windows, resized = Windows(), []
    toggle = lambda: (monkeypatch.setattr(cv2, "resizeWindow", lambda *a: resized.append(a)), 255)[1]
    _, _, first = run_main(monkeypatch, [255, toggle, ord("h"), 255, ord("h"), 255], windows=windows)
    assert first == [(1280, 758)]
    # Sahte pencere 640 genişlikte: H yalnızca yüksekliği değiştirir.
    assert resized == [(main.WINDOW, 640, 360), (main.WINDOW, 640, 379)]


@pytest.mark.skipif(sys.platform != "win32", reason="yalnızca Windows")
def test_dpi_awareness_is_enabled_once_safely():
    code = ("import ctypes, main; main.enable_dpi_awareness(); main.enable_dpi_awareness(); "
            "u = ctypes.windll.user32; u.GetThreadDpiAwarenessContext.restype = ctypes.c_void_p; "
            "print('farkindalik', u.GetAwarenessFromDpiAwarenessContext("
            "ctypes.c_void_p(u.GetThreadDpiAwarenessContext()))); print(main.screen_info())")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert "farkindalik 2" in result.stdout, result.stderr  # monitör başına


def test_dpi_failure_is_silent(monkeypatch):
    monkeypatch.setattr(main.sys, "platform", "linux")
    main.enable_dpi_awareness()
    assert main.screen_info() == (1.0, 1920, 1040)


@pytest.mark.parametrize("argv, expected", [([], True), (["--headless"], False)])
def test_program_entry_enables_dpi_before_opencv(argv, expected):
    """python main.py: farkındalık cv2 yüklenmeden önce açılır, --headless'ta açılmaz."""
    if sys.platform != "win32":
        pytest.skip("yalnızca Windows")
    code = f"""
import ctypes, runpy, sys
class Stop:
    def find_spec(self, name, *_):
        if name == "cv2":
            u = ctypes.windll.user32
            u.GetThreadDpiAwarenessContext.restype = ctypes.c_void_p
            print(u.GetAwarenessFromDpiAwarenessContext(ctypes.c_void_p(u.GetThreadDpiAwarenessContext())))
            sys.exit()
sys.meta_path.insert(0, Stop())
sys.argv = ["main.py", *{argv!r}]
runpy.run_path("main.py", run_name="__main__")
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.stdout.strip() == ("2" if expected else "0"), result.stderr
