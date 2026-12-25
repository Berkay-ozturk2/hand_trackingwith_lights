"""Kamera dışı alt kısayol şeridi, yardım paneli ve ayrı yardım penceresi: kamerasız testler."""
import time

import cv2
import numpy as np
import pytest

import config
import hud
import main
from detector import ControlState, analyze_hand
from recorder import load_recording

W, H = config.FRAME_WIDTH, config.FRAME_HEIGHT
SIZES = [(1920, 1080), (1280, 720), (640, 360), (480, 640), (320, 240)]
EVERYTHING = dict(audio_on=True, vcam_on=True, recording=True, debug_on=True, help_on=True,
                  particles="FIREFLY", arc_on=True)


def labels_of(control, **flags):
    return [text for group in hud.shortcut_items(control, **flags) for text, _ in group]


def with_region(**fields):
    region = config.RegionState(id=1, bbox=(10, 10, 60, 60), mode=config.MODES[0])
    return ControlState(regions=[region], selected_region_idx=0, **fields)


def scene(width=W, height=H):
    return np.random.default_rng(5).integers(0, 256, (height, width, 3), dtype=np.uint8)


def record_text(monkeypatch):
    """Çizilen yazılar: (metin, (x1, y1, x2, y2), renk)."""
    drawn, real = [], hud.put_text

    def spy(frame, text, origin, size, color, thickness=1):
        (width, height), base = cv2.getTextSize(text, hud.FONT, size * config.UI_SCALE,
                                                hud.px(thickness))
        x, y = origin
        drawn.append((text, (x, y - height, x + width, y + base), color))
        real(frame, text, origin, size, color, thickness)

    monkeypatch.setattr(hud, "put_text", spy)
    return drawn


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("orb_mode", [True, False])
def test_bar_is_added_below_and_camera_pixels_are_untouched(size, orb_mode):
    frame = scene(*size)
    before = frame.copy()
    out = hud.append_shortcut_bar(frame, hud.shortcut_items(ControlState(orb_mode=orb_mode)))
    bar = hud.px(hud.BAR_HEIGHT)
    assert 34 <= hud.BAR_HEIGHT <= 40
    assert out.shape == (size[1] + bar, size[0], 3) and out.dtype == np.uint8
    np.testing.assert_array_equal(out[:size[1]], before)
    np.testing.assert_array_equal(frame, before)  # girdi de değişmedi
    assert out[size[1]:].mean() < 80  # koyu zemin
    assert out[size[1] + 1:].max() > 90  # yazı var


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("orb_mode", [True, False])
@pytest.mark.parametrize("flags", [{}, EVERYTHING])
def test_labels_fit_and_do_not_overlap(monkeypatch, size, orb_mode, flags):
    width, height = size
    drawn = record_text(monkeypatch)
    control = with_region(orb_mode=orb_mode, back_aura="SPECTRUM", bokeh="STRONG", locked=True)
    items = hud.shortcut_items(control, **flags)
    out = hud.append_shortcut_bar(scene(width, height), items)
    assert [text for text, _, _ in drawn] == labels_of(control, **flags)  # hiçbiri kırpılmadı
    for text, (x1, y1, x2, y2), _ in drawn:
        assert text.isascii()
        assert x1 >= 0 and x2 <= width
        assert y1 > height and y2 <= out.shape[0]
    for i, (_, a, _) in enumerate(drawn):
        for _, b, _ in drawn[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_text_is_readable_at_required_sizes():
    for orb_mode in (True, False):
        control = with_region(orb_mode=orb_mode, bokeh="STRONG", locked=True)
        groups = tuple(tuple(t for t, _ in group)
                       for group in hud.shortcut_items(control, **EVERYTHING))
        size, _, dividers, rows = hud._bar_layout(groups, 1280)
        assert size >= 0.38 and rows == 1 and len(dividers) == len(groups) - 1
        size, _, dividers, rows = hud._bar_layout(groups, 640)
        assert size >= 0.25 and rows == 2 and len(dividers) == len(groups) - 2


def test_dividers_stand_between_groups():
    control = with_region()
    groups = tuple(tuple(t for t, _ in group) for group in hud.shortcut_items(control))
    size, spots, dividers, _ = hud._bar_layout(groups, W)
    flat = [t for group in groups for t in group]
    first = 0
    for group, (x, _) in zip(groups, dividers):
        first += len(group)
        assert spots[first - 1][0] + hud.text_width(flat[first - 1], size) + 4 < x < spots[first][0] - 4
    out = hud.append_shortcut_bar(scene(), hud.shortcut_items(control))
    for x, _ in dividers:
        assert tuple(out[H + hud.px(hud.BAR_HEIGHT) // 2, x]) == hud.BAR_LINE


def test_groups_of_each_mode():
    names = lambda control, **flags: [[t for t, _ in g] for g in hud.shortcut_items(control, **flags)]
    effects = ["F:Bokeh", "E:Aura", "G:Rim", "M:Audio"]
    assert names(ControlState(locked=False)) == [
        ["N:Mode", "+/-:Dim", "O:Off"], effects, ["T:Orb", "L:Lock", "V:VCam", "H:HUD", "K:Help"]]
    assert names(ControlState(orb_mode=True), audio_on=True) == [
        ["C:Color", "L:Grip", "X:Clear"], effects + ["A:Style", "S:Source"],
        ["T:Light", "V:VCam", "H:HUD", "K:Help"]]


def test_region_keys_only_when_a_region_exists():
    region_keys = {"Tab/0-9:Reg", "Z:Del", "R:Clear"}
    assert not region_keys & set(labels_of(ControlState()))
    assert region_keys <= set(labels_of(with_region()))
    assert not region_keys & set(labels_of(with_region(orb_mode=True)))


@pytest.mark.parametrize("orb_mode", [True, False])
def test_rare_keys_are_hidden_until_active(orb_mode):
    control = ControlState(orb_mode=orb_mode)
    plain = labels_of(control)
    assert not [t for t in plain if t.startswith(("B:", "D:", "U:", "ESC"))]
    assert set(labels_of(control, recording=True)) - set(plain) == {"B:Rec"}
    assert set(labels_of(control, debug_on=True)) - set(plain) == {"D:Debug"}
    help_keys = " ".join(hud.help_lines(orb_mode)[3])
    assert all(key in help_keys for key in ("B: record", "D: debug", "ESC: quit"))
    if not orb_mode:
        assert all(key in help_keys for key in ("U: undo", "N: next light mode", "+/-: brightness"))


def test_level_labels_follow_state():
    for level, label in (("OFF", "F:Bokeh"), ("SOFT", "F:Soft"), ("STRONG", "F:Strong")):
        assert label in labels_of(ControlState(bokeh=level))
    for mode, label in (("OFF", "E:Aura"), ("AURA", "E:Aura"), ("SPECTRUM", "E:Spec"),
                        ("WAVE", "E:Wave")):
        assert label in labels_of(ControlState(back_aura=mode))
    assert "L:Locked" in labels_of(ControlState(locked=True))


def test_top_hints_only_describe_gestures():
    for hint in (hud.HINT, hud.ORB_HINT):
        assert hint.isascii()
        assert not [part for part in hint.split(" | ") if part.startswith(("U:", "C:", "L:", "X:"))]


def test_active_recording_and_debug_are_highlighted(monkeypatch):
    drawn = record_text(monkeypatch)
    hud.append_shortcut_bar(scene(), hud.shortcut_items(ControlState(), recording=True, debug_on=True))
    colors = {text: color for text, _, color in drawn}
    blue, green, red = colors["B:Rec"]
    assert red > 200 and blue < 120 and green < 120
    assert colors["D:Debug"] == hud.BAR_COLORS[True]


@pytest.mark.parametrize("key, off, on", [
    ("M:", {}, {"audio_on": True}),
    ("V:", {}, {"vcam_on": True}),
    ("K:", {}, {"help_on": True}),
    ("F:", {"bokeh": "OFF"}, {"bokeh": "SOFT"}),
    ("E:", {"back_aura": "OFF"}, {"back_aura": "AURA"}),
    ("E:", {"back_aura": "OFF"}, {"back_aura": "SPECTRUM"}),
    ("G:", {"split_rim": False}, {"split_rim": True}),
    ("L:", {"locked": False}, {"locked": True}),
    ("O:", {"lights_off": False}, {"lights_off": True}),
])
def test_label_color_follows_state(monkeypatch, key, off, on):
    drawn = record_text(monkeypatch)
    colors = []
    for state in (off, on):
        drawn.clear()
        flags = {k: v for k, v in state.items() if k in EVERYTHING}
        control = ControlState(**{k: v for k, v in state.items() if k not in EVERYTHING})
        hud.append_shortcut_bar(scene(), hud.shortcut_items(control, **flags))
        colors.append(next(color for text, _, color in drawn if text.startswith(key)))
    assert colors == [hud.BAR_COLORS[False], hud.BAR_COLORS[True]]
    assert max(colors[0]) - min(colors[0]) == 0 and max(colors[1]) > max(colors[0]) + 80


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("orb_mode", [True, False])
def test_help_panel_stays_on_the_right(size, orb_mode):
    width, height = size
    frame = scene(width, height)
    before = frame.copy()
    hud.draw_help(frame, orb_mode)
    columns = np.flatnonzero((frame != before).any(axis=(0, 2)))
    assert columns[0] >= 0.57 * width  # sol yarı ve orta boş
    assert columns[-1] >= width - hud.px(8) - 2  # sağ kenara yaslı


# --- Ana döngü: sahte kamera, pencere ve sanal kamera ----------------------------------------------

class Windows:
    """Sahte pencere sistemi: gerçek OpenCV gibi, kapalı pencerenin boyutunu sormak hata verir."""

    def __init__(self):
        self.rects, self.images, self.opened = {}, {}, []
        self.mouse = None  # ana pencerenin fare işlevi

    def open(self, name, *_):
        self.opened.append(name)
        self.rects[name] = (640, 379)

    def resize(self, name, width, height):
        self.rects[name] = (width, height)

    def rect(self, name):
        if name not in self.rects:
            raise cv2.error("NULL window")
        return (0, 0, *self.rects[name])

    def close(self, name):
        if name not in self.rects:
            raise cv2.error("NULL window")
        del self.rects[name]

    def show(self, name, image):
        self.images.setdefault(name, []).append(image.copy())


def run_main(monkeypatch, keys, args=(), windows=None, hands=(), frames=None):
    """main()'i sahte donanımla, verilen tuşlarla çalıştırır: (yayın kareleri, yükseklikler, pencere).

    keys: tuş kodları ya da o karede çağrılan işlevler. frames: kamera bu kadar kareden sonra kesilir.
    """
    windows = windows or Windows()
    sent, shown, resized = [], [], []
    reads = iter(range(frames)) if frames else None

    class Camera:
        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.005)
            if reads is not None and next(reads, None) is None:
                return False, None
            return True, np.full((H, W, 3), 90, np.uint8)

        def release(self):
            pass

    class Tracker:
        def process(self, frame):
            return list(hands)

        def draw(self, frame, hand):
            pass

        def close(self):
            pass

    class Segmenter:
        def process(self, frame):
            return None

        def close(self):
            pass

    class VCam:
        active = False

        def start(self, width, height):
            self.active = (width, height) == (W, H)
            return self.active

        def send(self, frame):
            sent.append(frame.copy())
            return True

        def close(self):
            self.active = False

    keys = iter([*keys, main.ESC])
    monkeypatch.setattr(main, "open_camera", Camera)
    monkeypatch.setattr(main, "HandTracker", Tracker)
    monkeypatch.setattr(main, "AsyncPersonSegmenter", Segmenter)
    monkeypatch.setattr(main, "PersonSegmenter", Segmenter)
    monkeypatch.setattr(main, "VirtualCamera", VCam)
    def resize(name, width, height):
        if name == main.WINDOW:  # ana pencere 640 genişlikte kalır
            resized.append((width, height))
        else:
            windows.resize(name, width, height)

    def show(name, image):
        windows.show(name, image)
        if name == main.WINDOW:
            shown.append(image.shape[0])

    def wait_key(_):
        key = next(keys)
        return (key() or 255) if callable(key) else key

    monkeypatch.setattr(main, "screen_info", lambda: (1.0, 1920, 1040))
    monkeypatch.setattr(cv2, "namedWindow", windows.open)
    monkeypatch.setattr(cv2, "resizeWindow", resize)
    monkeypatch.setattr(cv2, "getWindowImageRect", windows.rect)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda name, _: float(name in windows.rects))
    monkeypatch.setattr(cv2, "destroyWindow", windows.close)
    monkeypatch.setattr(cv2, "destroyAllWindows", windows.rects.clear)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda name, function: setattr(windows, "mouse", function))
    monkeypatch.setattr(cv2, "imshow", show)
    monkeypatch.setattr(cv2, "waitKeyEx", wait_key)
    main.main(list(args))
    return sent, shown, resized


def test_virtual_camera_never_gets_the_bar(monkeypatch):
    sent, shown, resized = run_main(
        monkeypatch, [255, 255, ord("h"), 255, ord("h"), 255], ["--virtual-cam"])
    bar = H + hud.px(hud.BAR_HEIGHT)
    assert shown == [bar, bar, bar, H, H, bar, bar]  # H şeridi de gizler
    assert len(sent) == len(shown)
    assert {frame.shape for frame in sent} == {(H, W, 3)}
    assert all(np.ptp(frame[-60:, W // 2 - 50:W // 2 + 50]) < 40 for frame in sent)  # yazı yok
    # Pencere oranı her değişimde görüntüyü izler, genişliği korunur.
    assert resized == [(1280, round(1280 * bar / W)), (640, round(640 * H / W)),
                       (640, round(640 * bar / W))]


@pytest.mark.parametrize("locked", [True, False])
@pytest.mark.parametrize("keys, mode_index, dimmer", [
    ("n", 1, 1.0), ("N", 1, 1.0), ("--", 0, 0.8), ("__", 0, 0.8), ("--+", 0, 0.9), ("--=", 0, 0.9)])
def test_light_keys_work_in_lighting_even_when_locked(monkeypatch, locked, keys, mode_index, dimmer):
    machine = main.GestureStateMachine()
    machine.state.locked = locked
    monkeypatch.setattr(main, "GestureStateMachine", lambda: machine)
    run_main(monkeypatch, map(ord, keys))
    assert machine.state.locked is locked
    assert machine.state.mode_index == mode_index
    assert machine.state.dimmer == pytest.approx(dimmer)


def test_light_keys_are_ignored_in_orb_mode(monkeypatch):
    machine = main.GestureStateMachine()
    monkeypatch.setattr(main, "GestureStateMachine", lambda: machine)
    run_main(monkeypatch, map(ord, "n--"), ["--orb"])
    assert machine.state.mode_index == 0 and machine.state.dimmer == 1.0


# --- Ayrı yardım penceresi -------------------------------------------------------------------------

@pytest.mark.parametrize("size", [(520, 560), (340, 360), (900, 1000), (700, 200), (200, 700)])
@pytest.mark.parametrize("orb_mode", [True, False])
def test_help_window_text_fits(monkeypatch, size, orb_mode):
    drawn = record_text(monkeypatch)
    monkeypatch.setattr(hud, "_help_fonts", lambda _: None)  # cv2 yedek yolu; Pillow: test_help_window.py
    image = hud.render_help_window(orb_mode, size)
    assert image.shape == (size[1], size[0], 3) and image.dtype == np.uint8
    title, gestures, keys_title, keys = hud.help_lines(orb_mode)
    assert [text for text, _, _ in drawn] == [title, *gestures, keys_title, *keys]  # kırpılan satır yok
    bottom = 0
    for text, (x1, y1, x2, y2), _ in drawn:
        assert text.isascii()
        assert x1 >= 0 and x2 <= size[0] and y1 >= 0 and y2 <= size[1]
        assert (y1 + y2) / 2 > bottom  # satırlar sırayla iner
        bottom = (y1 + y2) / 2
    assert np.median(image) < 60  # koyu zemin


def test_help_window_default_size_and_tiny_window():
    assert hud.render_help_window(False).shape == (560, 520, 3)
    for size in ((1, 1), (40, 20), (3, 600)):
        assert hud.render_help_window(True, size).shape == (size[1], size[0], 3)


def test_help_window_never_touches_preview_or_virtual_camera(monkeypatch, sample_recording):
    side, points = next(hands[0] for _, hands in load_recording(sample_recording)[0] if hands)
    hand = analyze_hand(points, side)
    machine_class = main.GestureStateMachine

    def locked_machine():  # kilitliyken el, görüntüyü zamana bağlı değiştirmez
        machine = machine_class()
        machine.state.locked = True
        return machine

    monkeypatch.setattr(main, "GestureStateMachine", locked_machine)
    wait = lambda: time.sleep(0.03)  # el algılama sonucu gelsin
    results = []
    for key in (255, ord("k")):  # aynı akış: yardımsız, yardım açılıp kapanırken
        windows = Windows()
        # H ve D: her çalıştırmada değişen FPS yazısı ve iskelet kapalı.
        sent, _, _ = run_main(monkeypatch, [ord("h"), ord("d"), wait, wait, key, wait, wait, key, wait],
                              ["--virtual-cam"], windows, [hand])
        results.append((windows, sent))
    (plain, plain_sent), (helped, helped_sent) = results
    assert main.HELP_WINDOW not in plain.images and len(helped.images[main.HELP_WINDOW]) == 1
    assert len(plain_sent) == len(helped_sent) == 10
    for first, second in ((plain_sent, helped_sent),
                          (plain.images[main.WINDOW][2:], helped.images[main.WINDOW][2:])):
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a, b)
    assert not helped.rects  # çıkışta tüm pencereler kapandı


def test_help_window_redraws_only_on_mode_or_size_change(monkeypatch):
    windows, counts, name = Windows(), [], main.HELP_WINDOW
    count = lambda: counts.append(len(windows.images.get(name, [])))
    run_main(monkeypatch, [
        ord("?"), 255, 255, count,
        lambda: windows.resize(name, 400, 700), 255, count,
        lambda: windows.resize(name, 0, 0), 255, count,  # simge durumu
        lambda: windows.resize(name, 400, 700), 255, count,
        ord("t"), 255, count,
    ], windows=windows)
    assert counts == [1, 2, 2, 2, 3]
    assert [image.shape for image in windows.images[name]] == [(560, 520, 3), (700, 400, 3), (700, 400, 3)]


def test_closing_help_with_x_keeps_the_app_running(monkeypatch):
    windows, seen, name = Windows(), [], main.HELP_WINDOW
    look = lambda: seen.append(name in windows.rects)
    _, shown, _ = run_main(monkeypatch, [
        ord("k"), look, lambda: windows.resize(name, 450, 480), 255, lambda: windows.close(name), look, 255,
        ord("k"), look,  # X'ten sonra tek basış yeniden açar
        lambda: (windows.close(name), ord("k"))[1], look,  # X ile K aynı karede
        ord("K"), look], windows=windows)
    assert seen == [True, False, True, True, False]
    assert len(shown) == 14  # ana döngü ESC'ye kadar sürdü
    assert windows.images[name][-1].shape == (480, 450, 3)  # son boyut korundu


def test_debug_block_stays_visible_while_help_is_open(monkeypatch, sample_recording):
    side, points = next(hands[0] for _, hands in load_recording(sample_recording)[0] if hands)
    calls, windows = [], Windows()
    monkeypatch.setattr(main, "draw_debug_block",
                        lambda *_: calls.append(main.HELP_WINDOW in windows.rects))
    wait = lambda: time.sleep(0.03)
    run_main(monkeypatch, [wait, wait, ord("k"), 255, 255], windows=windows,
             hands=[analyze_hand(points, side)])
    assert True in calls


def test_headless_opens_no_window(monkeypatch):
    windows = Windows()
    sent, shown, _ = run_main(monkeypatch, [ord("k")], ["--headless"], windows, frames=5)
    assert sent and not shown and not windows.opened
