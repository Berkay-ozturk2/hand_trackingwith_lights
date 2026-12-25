"""Bölge şekli, dört düğmeli çubuk, elle ve fareyle taşıma/boyutlandırma: kamerasız testler."""
import cv2
import numpy as np
import pytest

import config
import hud
import main
import regionbar
from detector import ControlState, Gesture, GestureStateMachine
from lighting import VirtualLightingEngine
from test_light_paint import hand
from test_shortcut_bar import Windows, run_main

W, H, DT = config.FRAME_WIDTH, config.FRAME_HEIGHT, 1 / 30
BOX = (400, 200, 800, 500)
KINDS = [kind for kind, _, _ in regionbar.buttons()]


def region(bbox=BOX, number=1, **fields):
    return config.RegionState(id=number, bbox=bbox, mode=config.MODES[2], **fields)


def machine_with(clock, *regions, editing=None):
    machine = GestureStateMachine(clock=clock)
    state = machine.state
    state.locked, state.regions = False, list(regions) or [region()]
    state.selected_region_idx, state.editing_region_id = 0, editing
    return machine


def feed(machine, clock, make, seconds):
    """make(t): t anındaki el listesi (t: 0..1)."""
    count = round(seconds / DT)
    for k in range(count):
        clock.advance(DT)
        machine.update(make((k + 1) / count), (W, H))


def path(start, end, kind="open", **kwargs):
    return lambda t: [hand(*(np.array(start) + t * np.subtract(end, start)), kind, **kwargs)]


def inside(bbox):
    x1, y1, x2, y2 = bbox
    return 0 <= x1 < x2 <= W - 1 and 0 <= y1 < y2 <= H - 1


def size(bbox):
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def center(bbox):
    """Merkezin iki katı: tam sayı, yuvarlamasız karşılaştırılır."""
    return bbox[0] + bbox[2], bbox[1] + bbox[3]


def largest(bbox):
    """Merkez oynamadan sığan en büyük boyut."""
    return tuple(min(total, 2 * (side - 1) - total) for total, side in zip(center(bbox), (W, H)))


# --- Işık katmanı ----------------------------------------------------------------------------------

def light(engine, control, frames=1):
    for _ in range(frames):
        output = engine.apply(np.full((H, W, 3), 120, np.uint8), control)
    return output


def test_ellipse_mask_is_empty_at_corners_and_full_in_the_middle():
    engine = VirtualLightingEngine()
    engine._build_grid(W, H)
    x1, y1, x2, y2 = (v // config.MASK_SCALE for v in BOX)
    ellipse, rect = engine._target_mask(BOX, "ellipse"), engine._target_mask(BOX)
    for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
        assert ellipse[y, x] < 0.01 < rect[y, x]
    assert ellipse[(y1 + y2) // 2, (x1 + x2) // 2] > 0.98
    assert ellipse.sum() == pytest.approx(np.pi / 4 * (x2 - x1) * (y2 - y1), rel=0.03)


def test_shape_change_updates_the_same_layer():
    engine, control = VirtualLightingEngine(), ControlState(regions=[region()])
    light(engine, control, 30)
    layer = engine.layers[1]
    for shape in ("ellipse", "rect", "ellipse"):
        control.regions[0].shape = shape
        light(engine, control)
        assert list(engine.layers) == [1] and engine.layers[1] is layer
        np.testing.assert_array_equal(layer.target, engine._target_mask(BOX, shape))
    light(engine, control, 60)
    np.testing.assert_allclose(layer.mask, layer.target, atol=0.02)


def test_dragged_region_is_followed_without_lag_or_ghosts():
    engine, control = VirtualLightingEngine(), ControlState(regions=[region()])
    light(engine, control, 30)
    control.dragging_region_id = 1
    for step in range(1, 12):
        control.regions[0].bbox = (400 - 30 * step, 200, 800 - 30 * step, 500)
        light(engine, control)
        assert list(engine.layers) == [1]
        np.testing.assert_allclose(engine.layers[1].mask, engine.layers[1].target, atol=1e-6)
    assert engine.layers[1].mask[350 // 4, 780 // 4] < 0.01  # eski yerde ışık kalmadı


def test_region_id_reused_after_delete():
    engine, control = VirtualLightingEngine(), ControlState(regions=[region()])
    light(engine, control, 30)
    control.regions = [region((50, 50, 250, 250))]
    light(engine, control, 60)
    assert list(engine.layers) == [1]
    mask = engine.layers[1].mask
    assert mask[150 // 4, 150 // 4] > 0.9 and mask[350 // 4, 600 // 4] < 0.05


# --- Çubuk ve çizim --------------------------------------------------------------------------------

@pytest.mark.parametrize("frame_size", [(1280, 720), (640, 360), (180, 120)])
def test_five_buttons_fit_in_the_frame(frame_size):
    width, height = frame_size
    assert KINDS == ["toggle", "shape", "move", "resize", "close"]
    for bbox in ((0, 0, 60, 60), (width - 60, height - 40, width - 1, height - 1), (20, 20, width - 20, 90)):
        rects = regionbar.layout(bbox, frame_size)
        assert len(rects) == 5
        for x1, y1, x2, y2 in rects:
            assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        assert all(a[2] < b[0] for a, b in zip(rects, rects[1:]))
        assert [regionbar.hit(rects, (r[0] + r[2]) / 2, (r[1] + r[3]) / 2) for r in rects] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("bbox", [
    BOX, (0, 0, 110, 60), (W - 111, 0, W - 1, 60), (300, 90, 420, 160), (0, H - 70, 200, H - 1),
    (500, 0, 700, H - 1), (0, 0, 300, H - 1), (W - 300, 0, W - 1, H - 1), (40, 100, W - 40, H - 30)])
@pytest.mark.parametrize("scale", [0.5, 1, 1.5])  # 640x360, 1280x720, 1920x1080
def test_buttons_stay_outside_the_box_and_off_the_handles(monkeypatch, bbox, scale):
    for name in ("GAP", "SIZE", "OFFSET", "TOP"):
        monkeypatch.setattr(config, f"REGION_WIDGET_{name}", scale * getattr(config, f"REGION_WIDGET_{name}"))
    margin = scale * config.REGION_HANDLE_MARGIN
    x1, y1, x2, y2 = (round(scale * v) for v in bbox)
    for left, top, right, bottom in regionbar.layout((x1, y1, x2, y2), (round(scale * W), round(scale * H))):
        assert 0 <= left and 0 <= top and right <= scale * W and bottom <= scale * H
        assert right < x1 or left > x2 or bottom < y1 or top > y2  # numara etiketi kutunun içindedir
        for x, y in regionbar.handles((x1, y1, x2, y2)).values():
            assert right < x - margin or left > x + margin or bottom < y - margin or top > y + margin


def test_buttons_are_above_the_box_or_below_when_there_is_no_room():
    above, below = regionbar.layout(BOX, (W, H)), regionbar.layout((400, 100, 800, 400), (W, H))
    assert above[-1][2] == below[-1][2] == 800  # sağ kenara hizalı
    assert 0 < BOX[1] - above[0][3] <= config.REGION_WIDGET_OFFSET + 1
    assert below[0][1] > 400  # üstünde durum kapsülü var


def test_full_frame_region_keeps_label_and_corners_visible():
    for x1, y1, x2, y2 in regionbar.layout((0, 0, W - 1, H - 1), (W, H)):
        assert y1 > H / 2 and y2 < H - config.REGION_HANDLE_MARGIN
        assert x1 > config.REGION_HANDLE_MARGIN and x2 < W - config.REGION_HANDLE_MARGIN


def press(machine, clock, kind):
    rect = regionbar.layout(machine.state.editing.bbox, (W, H))[KINDS.index(kind)]
    point = ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)
    feed(machine, clock, path(point, point, "index"), 0.75 if kind in ("move", "resize") else 1.0)
    return point


def test_shape_button_toggles_and_undoes(clock):
    machine = machine_with(clock, editing=1)
    press(machine, clock, "shape")
    assert machine.state.regions[0].shape == "ellipse"  # tek seferlik: parmak durdukça tekrarlamaz
    machine.undo()
    assert machine.state.regions[0].shape == "rect"


def test_ellipse_hit_test(clock):
    machine = machine_with(clock, region(shape="ellipse"))
    assert machine._region_at(600, 350) and machine._region_at(400 - 10, 350)
    assert machine._region_at(410, 210) is None  # kutunun köşesi elipsin dışında
    machine.state.regions[0].shape = "rect"
    assert machine._region_at(410, 210)


def test_ellipse_outline_and_handles():
    def drawing(**kwargs):
        frame = np.zeros((H, W, 3), np.uint8)
        hud.draw_regions(frame, [region(shape="ellipse")], 0, **kwargs)
        return frame.any(axis=2)

    plain, handled = drawing(handles=False), drawing()
    assert plain[200, 600] and plain[350, 400] and not plain[200, 780]  # üst ve sol tepe; köşe yanı boş
    for x, y in ((400, 200), (800, 200), (400, 500), (800, 500)):
        assert handled[y, x] and not plain[y, x]
    for x, y in ((410, 350), (790, 350), (600, 210), (600, 490)):  # kenar ortaları: kenar boyunca kısa kapsül
        assert not handled[y, x]
    for x, y in ((403, 360), (797, 340), (610, 203), (590, 497)):
        assert handled[y, x]


def test_modes_look_different():
    def drawing(**kwargs):
        frame = np.zeros((H, W, 3), np.uint8)
        hud.draw_regions(frame, [region()], 0, 1, **kwargs)
        return frame

    plain, moved, resized = drawing(), drawing(moving_id=1), drawing(resizing_id=1)
    assert not plain[350, 600].any()
    for image, color in ((moved, hud.MOVE_COLOR), (resized, hud.RESIZE_COLOR)):
        assert tuple(image[350, 600]) == color == tuple(image[200, 500])  # merkez işareti ve kenarlık
    assert (moved[200:207, 404:407] != resized[200:207, 404:407]).any()  # taşırken boyut tutamağı yok
    control = ControlState(regions=[region()], selected_region_idx=0)
    assert hud.edit_notice(control) == ""
    control.moving_region_id = 1
    assert hud.edit_notice(control).startswith("MOVING #1") and control.transforming_id == 1
    control.moving_region_id, control.resizing_region_id = None, 1
    assert hud.edit_notice(control).startswith("RESIZING #1") and control.transforming_id == 1


# --- Elle taşıma ve boyutlandırma -----------------------------------------------------------------------------------

def moving(clock, *regions):
    machine = machine_with(clock, *regions, editing=1)
    point = press(machine, clock, "move")
    assert machine.state.moving_region_id == 1
    return machine, point


def resizing(clock, *regions):
    machine = machine_with(clock, *regions, editing=1)
    press(machine, clock, "resize")
    assert machine.state.resizing_region_id == 1 and machine.state.moving_region_id is None
    return machine


def test_one_hand_moves_and_stillness_places(clock):
    machine, point = moving(clock)
    state = machine.state
    feed(machine, clock, path(point, point, "index"), 1.5)
    assert state.moving_region_id == 1 and state.regions[0].bbox == BOX  # el kıpırdamadan onaylanmaz
    end = (point[0] - 200, point[1] + 100)
    feed(machine, clock, path(point, end, "index"), 0.7)
    feed(machine, clock, path(end, end, "index"), 0.4)
    assert state.moving_region_id == 1 and state.hold_label == "PLACE" and 0 < state.hold_progress < 1
    feed(machine, clock, path(end, end, "index"), 0.5)
    assert state.moving_region_id is None and state.hold_point is None
    placed = state.regions[0].bbox
    assert placed == pytest.approx((200, 300, 600, 600), abs=3) and size(placed) == size(BOX)
    feed(machine, clock, path(end, end, "index"), 2.0)
    assert state.moving_region_id is None  # düğmede duran parmak yeniden başlatmaz
    assert machine.undo() and state.regions[0].bbox == BOX
    assert not machine.undo()  # tek adımdı


def test_move_stays_inside_the_frame(clock):
    machine, _ = moving(clock)
    feed(machine, clock, path((600, 300), (-900, -700)), 0.8)
    feed(machine, clock, path((-900, -700), (-900, -700)), 0.3)
    assert machine.state.regions[0].bbox == (0, 0, 400, 300)


def test_fast_hand_is_followed_closely(clock):
    machine, (x, y) = moving(clock)
    feed(machine, clock, path((x, y), (x - 300, y), "index"), 0.3)
    assert machine.state.regions[0].bbox[0] == pytest.approx(100, abs=20)


def pair(across, down=0, kind="open"):
    return [hand(600 - across / 2, 300 - down / 2, kind, 1), hand(600 + across / 2, 300 + down / 2, kind, 2)]


@pytest.mark.parametrize("start, to, expected", [
    ((400, 0), (600, 0), (600, 300)),  # yatay açma, eller aynı hizada: yalnızca genişlik
    ((400, 0), (250, 0), (250, 300)),
    ((300, 100), (300, 250), (400, 450)),  # dikey açma: yalnızca yükseklik
    ((300, 200), (300, 80), (400, 180)),
    ((0, 200), (0, 300), (400, 400)),  # eller üst üste: yatay açıklık sıfır
    ((200, 100), (350, 200), (550, 400)),  # çapraz: ikisi birden
    ((400, 0), (20, 0), (config.ROI_MIN_SIZE_RATIO * W, 300)),
    ((400, 300), (400, 0), (400, config.ROI_MIN_SIZE_RATIO * H)),
    ((400, 0), (3000, 0), (1200, 300)),  # sol kenara dayanınca durur, sağa itilmez
    ((400, 0), (400, 3000), (400, 700))])
def test_resize_mode_changes_each_axis_and_never_the_center(clock, start, to, expected):
    machine = resizing(clock)
    centers = set()

    def hands(t):
        centers.add(center(machine.state.regions[0].bbox))
        return pair(*(np.array(start) + t * np.subtract(to, start)))

    feed(machine, clock, lambda t: hands(0), 0.1)
    feed(machine, clock, hands, 0.8)
    feed(machine, clock, lambda t: hands(1), 0.3)
    box = machine.state.regions[0].bbox
    assert centers == {center(BOX)} == {center(box)}  # her karede, piksel piksel
    assert inside(box) and size(box) == pytest.approx(expected, abs=3)
    for axis in (0, 1):
        if start[axis] == to[axis]:
            assert box[axis::2] == BOX[axis::2]
    assert machine.undo() and machine.state.regions[0].bbox == BOX and machine.state.resizing_region_id is None
    assert not machine.undo()


def test_resize_mode_waits_for_two_hands_and_continues(clock):
    machine = resizing(clock)
    state = machine.state
    feed(machine, clock, path((300, 300), (900, 600)), 1.0)  # tek el: ne yer ne boyut değişir
    assert state.regions[0].bbox == BOX
    feed(machine, clock, lambda t: pair(300 + 100 * t), 0.5)
    feed(machine, clock, lambda t: pair(400), 0.2)
    wide = state.regions[0].bbox
    assert size(wide) == pytest.approx((500, 300), abs=8)  # yavaş harekette yumuşatma payı
    feed(machine, clock, path((800, 300), (200, 100)), 1.0)
    feed(machine, clock, path((200, 100), (200, 100)), 2.0)  # tek sabit el boyutu onaylamaz, bekler
    feed(machine, clock, lambda t: [], 1.0)
    feed(machine, clock, lambda t: pair(700, 200), 0.2)  # yeni açıklık yeni referanstır: sıçrama yok
    assert state.regions[0].bbox == wide and state.resizing_region_id == 1
    feed(machine, clock, lambda t: pair(700, 200 + 100 * t), 0.5)
    feed(machine, clock, lambda t: pair(700, 300), 0.4)
    assert state.hold_label == "SET SIZE" and 0 < state.hold_progress < 1
    feed(machine, clock, lambda t: pair(700, 300), 0.5)
    box = state.regions[0].bbox
    assert state.resizing_region_id is None and machine.notice == "REGION RESIZED"
    assert size(box) == pytest.approx((500, 400), abs=8) and center(box) == center(BOX)
    assert machine.undo() and state.regions[0].bbox == BOX and not machine.undo()  # tek adım


def test_move_mode_ignores_the_second_hand(clock):
    machine, (x, y) = moving(clock)
    state = machine.state
    sizes = set()

    def both(first, second):
        sizes.add(size(state.regions[0].bbox))
        return [hand(*second, "open", 2), hand(*first, "open", 1)]  # sıra değişse de tutan el izlenir

    feed(machine, clock, lambda t: both((x + 100 * t, y), (900 + 300 * t, 300 + 300 * t)), 0.6)
    feed(machine, clock, lambda t: both((x + 100, y), (1200 - 1000 * t, 600)), 0.3)
    before = state.regions[0].bbox
    assert before == pytest.approx((500, 200, 900, 500), abs=2)
    feed(machine, clock, lambda t: [hand(200, 600, "open", 2)], 0.1)  # tutan el gitti: diğeri sıçratmadan alır
    assert state.regions[0].bbox == before and sizes == {size(BOX)}
    assert machine.undo() and state.regions[0].bbox == BOX and not machine.undo()


@pytest.mark.parametrize("finish", ["fist", "key", "lost", "lock", "orb"])
def test_other_ways_to_finish_keep_the_place(clock, finish):
    machine, _ = moving(clock)
    state = machine.state
    feed(machine, clock, path((600, 300), (700, 300)), 0.5)
    place = state.regions[0].bbox
    assert place != BOX
    if finish == "fist":
        feed(machine, clock, path((700, 300), (700, 300), "fist"), 0.3)
        assert state.moving_region_id is None
        feed(machine, clock, path((700, 300), (700, 300), "fist"), 3.0)
        assert not state.lantern  # aynı yumruk feneri açmaz
    elif finish == "key":
        assert machine.finish_move() and not machine.finish_move()
    elif finish == "lost":
        feed(machine, clock, lambda t: [], config.REGION_MOVE_LOST_SECONDS + 0.2)
    elif finish == "lock":
        machine.toggle_lock()
    else:
        machine.set_orb_mode(True)
    assert state.moving_region_id is None and state.regions[0].bbox == place
    machine.undo()
    assert state.regions[0].bbox == BOX


@pytest.mark.parametrize("finish", ["fist", "key", "lost", "lock", "orb"])
def test_other_ways_to_finish_keep_the_size(clock, finish):
    machine = resizing(clock)
    state = machine.state
    feed(machine, clock, lambda t: pair(300 + 200 * t), 0.5)
    box = state.regions[0].bbox
    assert box != BOX
    if finish == "fist":  # tek yumruk yeter
        feed(machine, clock, path((700, 300), (700, 300), "fist"), 0.3)
    elif finish == "key":
        assert machine.finish_move() and not machine.finish_move()
    elif finish == "lost":
        feed(machine, clock, lambda t: [], config.REGION_MOVE_LOST_SECONDS + 0.2)
    elif finish == "lock":
        machine.toggle_lock()
    else:
        machine.set_orb_mode(True)
    assert state.held_region_id is None and state.regions[0].bbox == box
    assert machine.undo() and state.regions[0].bbox == BOX


@pytest.mark.parametrize("start", [moving, resizing])
def test_undo_without_a_change_only_leaves_the_mode(clock, start):
    machine = start(clock)
    machine = machine[0] if isinstance(machine, tuple) else machine
    machine._undo.append("eski adım")
    assert machine.undo() and machine.state.held_region_id is None
    assert machine._undo == ["eski adım"]


def test_gestures_wait_while_moving(clock):
    machine, _ = moving(clock)
    state = machine.state
    state.paint_mode = "HOLD"
    assert not state.painting
    feed(machine, clock, path((600, 300), (900, 400)), 1.0)
    assert not state.spot_active and state.gesture is Gesture.NONE and len(state.regions) == 1


# --- Fare ------------------------------------------------------------------------------------------

def drag(machine, start, *stops, flags=0):
    mouse = main.RegionMouse(machine)
    mouse.configure(True, (W, H))
    mouse(cv2.EVENT_LBUTTONDOWN, *start, cv2.EVENT_FLAG_LBUTTON | flags)
    for stop in stops:
        mouse(cv2.EVENT_MOUSEMOVE, *stop, cv2.EVENT_FLAG_LBUTTON | flags)
    mouse(cv2.EVENT_LBUTTONUP, *(stops or [start])[-1], flags)
    return machine.state


def test_mouse_moves_selects_and_undoes_in_one_step(clock):
    machine = machine_with(clock, region(), region((900, 100, 1200, 300), 2))
    state = drag(machine, (1000, 200), (980, 220), (900, 300))
    assert state.selected_region_idx == 1 and state.dragging_region_id is None
    assert state.regions[1].bbox == (800, 200, 1100, 400) and state.regions[0].bbox == BOX
    assert machine.undo() and state.regions[1].bbox == (900, 100, 1200, 300)
    assert not machine.undo()
    drag(machine, (1000, 200), (5000, -5000))
    assert state.regions[1].bbox == (W - 1 - 300, 0, W - 1, 200)


@pytest.mark.parametrize("corner, stop, expected", [
    ((400, 200), (300, 100), (300, 100, 800, 500)),
    ((800, 200), (900, 150), (400, 150, 900, 500)),
    ((400, 500), (350, 600), (350, 200, 800, 600)),
    ((800, 500), (5000, 5000), (400, 200, W - 1, H - 1))])
def test_mouse_corner_resizes(clock, corner, stop, expected):
    machine = machine_with(clock)
    grab = (corner[0] + 8, corner[1] - 8)  # köşe payı içinde; tutma farkı sıçratmaz
    state = drag(machine, grab, (stop[0] + 8, stop[1] - 8))
    assert state.regions[0].bbox == expected
    machine.undo()
    assert state.regions[0].bbox == BOX


@pytest.mark.parametrize("corner", [(400, 200), (800, 200), (400, 500), (800, 500)])
def test_mouse_resize_keeps_the_minimum_size(clock, corner):
    machine = machine_with(clock)
    state = drag(machine, corner, (1200 - corner[0], 700 - corner[1]))  # karşı köşeye
    width, height = size(state.regions[0].bbox)
    assert width == pytest.approx(config.ROI_MIN_SIZE_RATIO * W, abs=1)
    assert height == pytest.approx(config.ROI_MIN_SIZE_RATIO * H, abs=1)


SIDES = [((400, 350), 0), ((800, 350), 2), ((600, 200), 1), ((600, 500), 3)]  # (tutamak, değişen bbox sırası)


@pytest.mark.parametrize("handle, index", SIDES)
def test_mouse_side_changes_only_its_own_edge(clock, handle, index):
    machine = machine_with(clock)
    x, y = handle
    state = drag(machine, (x + 9, y - 9), (x + 9 + 40, y - 9 + 30))  # tutma farkı sıçratmaz
    expected = list(BOX)
    expected[index] += 30 if index % 2 else 40
    assert state.regions[0].bbox == tuple(expected)
    assert machine.undo() and state.regions[0].bbox == BOX and not machine.undo()


@pytest.mark.parametrize("handle, index", SIDES)
@pytest.mark.parametrize("outward", [True, False])
def test_mouse_side_keeps_limits(clock, handle, index, outward):
    machine = machine_with(clock)
    sign = (-1 if index < 2 else 1) * (1 if outward else -1)
    box = drag(machine, handle, (handle[0] + sign * 5000, handle[1] + sign * 5000)).regions[0].bbox
    axis = index % 2
    limit = (W, H)[axis] * config.ROI_MIN_SIZE_RATIO
    if outward:
        assert box[index] == (0, 0, W - 1, H - 1)[index]
    else:
        assert size(box)[axis] == pytest.approx(limit, abs=1)
    assert [v for i, v in enumerate(box) if i != index] == [v for i, v in enumerate(BOX) if i != index]


def test_side_handles_exist_only_on_the_selected_region(clock):
    machine = machine_with(clock, region(), region((900, 100, 1200, 300), 2))
    state = drag(machine, (905, 200), (925, 200))  # seçili olmayanın kenarından: seçer ve taşır
    assert state.selected_region_id == 2 and state.regions[1].bbox == (920, 100, 1220, 300)
    drag(machine, (925, 200), (945, 200))
    assert state.regions[1].bbox == (940, 100, 1220, 300)


@pytest.mark.parametrize("corner", [(400, 200), (800, 200), (400, 500), (800, 500)])
@pytest.mark.parametrize("move", [(60, 5), (-90, 15), (0, -70), (5000, 5000), (-5000, -5000)])
def test_shift_corner_keeps_the_ratio_and_the_opposite_corner(clock, corner, move):
    machine = machine_with(clock)
    stop = corner[0] + move[0], corner[1] + move[1]
    box = drag(machine, corner, stop, flags=cv2.EVENT_FLAG_SHIFTKEY).regions[0].bbox
    opposite = 1200 - corner[0], 700 - corner[1]
    assert opposite[0] in box[::2] and opposite[1] in box[1::2] and inside(box)
    assert box != BOX and np.divide(*size(box)) == pytest.approx(4 / 3, rel=0.02)
    machine.undo()
    free = drag(machine, corner, stop).regions[0].bbox
    assert np.divide(*size(free)) != pytest.approx(4 / 3, rel=0.02)


@pytest.mark.parametrize("start", [(600, 350), (500, 300), (400, 200), (800, 350), (415, 185), (600, 512)])
def test_mouse_only_moves_in_move_mode(clock, start):
    machine, _ = moving(clock)
    state = drag(machine, start, (start[0] + 60, start[1] + 40), (start[0] + 90, start[1] + 50))
    assert state.regions[0].bbox == (490, 250, 890, 550)
    drag(machine, (start[0] + 90, start[1] + 50), (start[0], start[1] + 50))
    assert state.moving_region_id == 1 and state.regions[0].bbox == (400, 250, 800, 550)
    assert machine.undo() and state.regions[0].bbox == BOX and not machine.undo()  # mod boyunca tek adım


@pytest.mark.parametrize("start, move, expected", [
    ((700, 400), (50, 30), (500, 360)),  # içeriden: merkezden uzaklaştıkça büyür
    ((500, 300), (50, 25), (300, 250)),
    ((800, 350), (40, 90), (480, 300)),  # yan tutamak: yalnızca genişlik
    ((600, 200), (90, -40), (400, 380)),  # üst tutamak: yalnızca yükseklik
    ((400, 500), (-30, -20), (460, 260)),
    ((800, 500), (5000, 5000), (1200, 700))])
def test_mouse_only_resizes_from_the_center_in_resize_mode(clock, start, move, expected):
    machine = resizing(clock)
    state = drag(machine, start, (start[0] + move[0], start[1] + move[1]))
    box = state.regions[0].bbox
    assert size(box) == expected and center(box) == center(BOX) and state.resizing_region_id == 1
    assert machine.undo() and state.regions[0].bbox == BOX and not machine.undo()


def test_shift_keeps_the_ratio_in_resize_mode(clock):
    machine = resizing(clock)
    box = drag(machine, (800, 500), (880, 510), flags=cv2.EVENT_FLAG_SHIFTKEY).regions[0].bbox
    assert size(box)[0] > 440 and np.divide(*size(box)) == pytest.approx(4 / 3, rel=0.02)
    assert center(box) == center(BOX)


def test_hands_wait_during_a_mouse_drag_and_an_outside_click_ends_the_mode(clock):
    machine = resizing(clock)
    state, mouse = machine.state, main.RegionMouse(machine)
    mouse.configure(True, (W, H))
    feed(machine, clock, lambda t: pair(300), 0.1)
    mouse(cv2.EVENT_LBUTTONDOWN, 800, 350, cv2.EVENT_FLAG_LBUTTON)
    mouse(cv2.EVENT_MOUSEMOVE, 850, 350, cv2.EVENT_FLAG_LBUTTON)
    feed(machine, clock, lambda t: pair(300 + 300 * t), 0.5)
    assert size(state.regions[0].bbox) == (500, 300)
    mouse(cv2.EVENT_LBUTTONUP, 850, 350, 0)
    feed(machine, clock, lambda t: pair(600), 0.1)
    assert size(state.regions[0].bbox) == (500, 300)  # el, farenin bıraktığı boyuttan tutar
    mouse(cv2.EVENT_LBUTTONDOWN, 100, 650, cv2.EVENT_FLAG_LBUTTON)
    assert state.held_region_id is None and state.selected is None


@pytest.mark.parametrize("handle", [(x, y) for x in (400, 600, 800) for y in (200, 350, 500) if (x, y) != (600, 350)])
def test_a_drag_from_a_handle_never_turns_into_a_move(clock, handle):
    machine = machine_with(clock)
    grab = handle[0] - 17, handle[1] + 17  # yakalama payı 18 piksel
    for stop in ((600, 350), (900, 600), (100, 100), (650, 300)):
        box = drag(machine, grab, (600, 350), stop).regions[0].bbox
        fixed = [value for value, moved in zip(BOX, (handle[0] == 400, handle[1] == 200, handle[0] == 800,
                                                     handle[1] == 500)) if not moved]
        assert box != BOX and all(value in box for value in fixed)  # tutulmayan kenarlar yerinde
        machine.undo()


def wheel(machine, x, y, *turns, active=True, flags=0):
    mouse = main.RegionMouse(machine)
    mouse.configure(active, (W, H))
    for turn in turns:  # Windows: bir tık 120, flags'in üst 16 bitinde
        mouse(cv2.EVENT_MOUSEWHEEL, x, y, round(120 * turn) << 16 | flags)
    return machine.state.regions[0].bbox


@pytest.mark.parametrize("turn", [1, -1])
def test_wheel_scales_from_the_center_and_undoes_in_one_step(clock, turn):
    machine = machine_with(clock)
    box = wheel(machine, 600, 350, *[turn] * 5)
    factor = config.REGION_WHEEL_STEP ** (5 * turn)
    assert size(box) == pytest.approx((400 * factor, 300 * factor), abs=1)
    assert center(box) == center(BOX)
    assert machine.undo() and machine.state.regions[0].bbox == BOX and not machine.undo()


@pytest.mark.parametrize("bbox", [BOX, (0, 600, 130, H - 1), (100, 300, 1100, 370)])
def test_wheel_keeps_limits_ratio_and_center(clock, bbox):
    machine = machine_with(clock, region(bbox))
    x, y = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
    ratio = np.divide(*size(bbox))
    small = wheel(machine, x, y, *[-1] * 80)
    assert inside(small) and size(small)[0] >= config.ROI_MIN_SIZE_RATIO * W - 1
    assert size(small)[1] >= config.ROI_MIN_SIZE_RATIO * H - 1
    large = wheel(machine, (small[0] + small[2]) // 2, (small[1] + small[3]) // 2, *[1] * 80)
    assert center(small) == center(large) == center(bbox) and inside(large)
    assert any(side >= limit - 2 for side, limit in zip(size(large), largest(bbox)))  # yakın kenarda durur
    assert np.divide(*size(large)) == pytest.approx(ratio, rel=0.02)


@pytest.mark.parametrize("flag, axis", [(cv2.EVENT_FLAG_SHIFTKEY, 0), (cv2.EVENT_FLAG_CTRLKEY, 1)])
@pytest.mark.parametrize("turn", [1, -1])
def test_modified_wheel_changes_one_axis_from_the_center(clock, flag, axis, turn):
    machine = machine_with(clock)
    box = wheel(machine, 600, 350, *[turn] * 4, flags=flag)
    assert size(box)[axis] == pytest.approx(size(BOX)[axis] * config.REGION_WHEEL_STEP ** (4 * turn), abs=1)
    assert center(box) == center(BOX)
    assert box[1 - axis::2] == BOX[1 - axis::2]
    extreme = wheel(machine, 600, 350, *[turn] * 60, flags=flag)
    limit = largest(BOX)[axis] if turn > 0 else (W, H)[axis] * config.ROI_MIN_SIZE_RATIO
    assert size(extreme)[axis] == pytest.approx(limit, abs=1)
    assert inside(extreme) and center(extreme) == center(BOX) and extreme[1 - axis::2] == BOX[1 - axis::2]
    assert machine.undo() and machine.state.regions[0].bbox == BOX and not machine.undo()


@pytest.mark.parametrize("bbox", [(5, 300, 206, 451), (1000, 300, W - 1, 501), (500, 3, 801, 200), (700, 500, 900, 710)])
@pytest.mark.parametrize("way", ["wheel", "shift wheel", "ctrl wheel", "width keys", "height keys"])
def test_growing_near_an_edge_never_pushes_the_box(clock, bbox, way):
    machine = machine_with(clock, region(bbox))
    x, y = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
    flags = {"shift wheel": cv2.EVENT_FLAG_SHIFTKEY, "ctrl wheel": cv2.EVENT_FLAG_CTRLKEY}.get(way, 0)
    for _ in range(60):
        if "keys" in way:
            machine.nudge_selected(*(RIGHT if way == "width keys" else UP), True)
        else:
            wheel(machine, x, y, 1, flags=flags)
        box = machine.state.regions[0].bbox
        assert center(box) == center(bbox) and inside(box)
    sides = [a >= b - 2 for a, b in zip(size(box), largest(bbox))]
    assert any(sides) if way == "wheel" else sides["width" not in way and "shift" not in way]


def test_small_touchpad_steps_add_up(clock):
    machine = machine_with(clock)
    wheel(machine, 600, 350)
    assert size(wheel(machine, 600, 350, *[0.05] * 40)) == pytest.approx(
        (400 * config.REGION_WHEEL_STEP ** 2, 300 * config.REGION_WHEEL_STEP ** 2), abs=2)


def test_wheel_needs_the_pointer_on_the_selected_region(clock):
    machine = machine_with(clock, region(), region((900, 100, 1200, 300), 2))
    wheel(machine, 1000, 200, 3)  # seçili olmayan bölge
    wheel(machine, 100, 100, 3)  # boşluk
    wheel(machine, 600, H + 5, 3)  # alt şerit
    wheel(machine, 600, 350, 3, active=False)  # HUD gizli
    machine.state.dragging_region_id = 1
    wheel(machine, 600, 350, 3)
    machine.state.dragging_region_id = None
    machine.select_background()
    wheel(machine, 600, 350, 3)
    assert [r.bbox for r in machine.state.regions] == [BOX, (900, 100, 1200, 300)] and not machine.undo()


def test_click_and_empty_drag_change_nothing(clock):
    machine = machine_with(clock)
    state = drag(machine, (600, 300))
    drag(machine, (50, 50), (600, 300))
    assert state.regions[0].bbox == BOX and not machine.undo()


def test_mouse_ignores_the_bar_hidden_hud_and_released_button(clock):
    machine = machine_with(clock, region((400, 500, 800, H - 1)))
    state, mouse = machine.state, main.RegionMouse(machine)
    mouse.configure(True, (W, H))
    mouse(cv2.EVENT_LBUTTONDOWN, 800, H + 5, cv2.EVENT_FLAG_LBUTTON)  # şerit; köşe payında
    assert state.dragging_region_id is None
    mouse(cv2.EVENT_LBUTTONDOWN, 600, 600, cv2.EVENT_FLAG_LBUTTON)
    assert state.dragging_region_id == state.transforming_id == 1
    mouse(cv2.EVENT_MOUSEMOVE, 100, 100, 0)  # düğme pencere dışında bırakılmış
    assert state.dragging_region_id is None and state.regions[0].bbox == (400, 500, 800, H - 1)
    mouse(cv2.EVENT_LBUTTONDOWN, 600, 600, cv2.EVENT_FLAG_LBUTTON)
    mouse.configure(False, (W, H))
    assert state.dragging_region_id is None
    mouse(cv2.EVENT_LBUTTONDOWN, 600, 600, cv2.EVENT_FLAG_LBUTTON)
    assert state.dragging_region_id is None


def test_main_loop_connects_mouse_and_confirm_keys(monkeypatch):
    machine, windows, log = main.GestureStateMachine(), Windows(), []
    state = machine.state
    state.regions, state.selected_region_idx = [region()], 0
    monkeypatch.setattr(main, "GestureStateMachine", lambda: machine)

    def drag_left():
        start = state.regions[0].bbox[0]
        windows.mouse(cv2.EVENT_LBUTTONDOWN, start + 100, 300, cv2.EVENT_FLAG_LBUTTON, None)
        windows.mouse(cv2.EVENT_LBUTTONUP, start + 50, 300, 0, None)
        log.append(state.regions[0].bbox[0])

    start = lambda: machine._start_move(state.regions[0])
    size_start = lambda: machine._start_move(state.regions[0], resize=True)
    look = lambda: log.append(state.held_region_id)
    sent, shown, _ = run_main(monkeypatch, [
        255, drag_left, ord("h"), 255, drag_left, ord("h"), 255, ord("t"), 255, drag_left, ord("t"), 255,
        drag_left, start, look, main.ENTER, look, size_start, look, main.ESC, look], ["--virtual-cam"], windows)
    assert log == [350, 350, 350, 300, 1, None, 1, None]
    assert len(shown) == 22  # taşımayı onaylayan ESC uygulamayı kapatmadı
    assert {frame.shape for frame in sent} == {(H, W, 3)}


# --- Ok tuşları ------------------------------------------------------------------------------------

LEFT, UP, RIGHT, DOWN = (-1, 0), (0, -1), (1, 0), (0, 1)
WIN_ARROWS = {0x250000: LEFT, 0x260000: UP, 0x270000: RIGHT, 0x280000: DOWN}
X11_ARROWS = {65361: LEFT, 65362: UP, 65363: RIGHT, 65364: DOWN}


def test_arrow_keys_are_decoded():
    for code, way in (WIN_ARROWS | X11_ARROWS | {0x100000 + key: way for key, way in X11_ARROWS.items()}).items():
        assert main.decode_arrow_key(code) == (*way, False) and main.decode_arrow_key(code, True) == (*way, True)
        assert main.decode_preset_key(code, True) is None
    for code, way in X11_ARROWS.items():  # X11'de Shift kodun içindedir
        assert main.decode_arrow_key(0x10000 + code) == (*way, True)
    others = [-1, *range(256), *(0x100000 + ord(key) for key in "%&'(QRST"), 0x240000, 0x290000, 65360, 65365,
              *(0x700000 + (slot << 16) for slot in range(5)), *range(0xFFBE, 0xFFC3)]
    assert not any(main.decode_arrow_key(key, shift) for key in others for shift in (False, True))


STEP = config.REGION_KEY_STEP


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("way, moved, sized", [
    (LEFT, (400 - STEP, 200, 800 - STEP, 500), (400 + STEP // 2, 200, 800 - STEP // 2, 500)),
    (RIGHT, (400 + STEP, 200, 800 + STEP, 500), (400 - STEP // 2, 200, 800 + STEP // 2, 500)),
    (UP, (400, 200 - STEP, 800, 500 - STEP), (400, 200 - STEP // 2, 800, 500 + STEP // 2)),
    (DOWN, (400, 200 + STEP, 800, 500 + STEP), (400, 200 + STEP // 2, 800, 500 - STEP // 2))])
def test_arrows_move_and_shift_arrows_resize(clock, locked, way, moved, sized):
    machine = machine_with(clock)
    machine.state.locked = locked
    for resize, expected in ((False, moved), (True, sized)):
        machine.nudge_selected(*way, resize)
        assert machine.state.regions[0].bbox == expected
        for _ in range(100):  # basılı tutma: sınırda durur, tek geri alma adımıdır
            machine.nudge_selected(*way, resize)
        box = machine.state.regions[0].bbox
        assert inside(box) and size(box)[0] >= config.ROI_MIN_SIZE_RATIO * W - 1
        assert size(box)[1] >= config.ROI_MIN_SIZE_RATIO * H - 1
        assert center(box) == center(BOX) if resize else size(box) == size(BOX)
        assert machine.undo() and machine.state.regions[0].bbox == BOX and not machine.undo()


def test_arrows_need_a_selected_free_region(clock):
    machine = machine_with(clock)
    machine.select_background()
    machine.nudge_selected(1, 0)
    machine.select_region(1)
    machine.state.dragging_region_id = 1
    machine.nudge_selected(1, 0, True)
    assert machine.state.regions[0].bbox == BOX and not machine.undo()


def test_main_loop_connects_arrow_keys(monkeypatch):
    machine, shift, log = main.GestureStateMachine(), [False], []
    state = machine.state
    state.regions, state.selected_region_idx = [region()], 0
    monkeypatch.setattr(main, "GestureStateMachine", lambda: machine)
    monkeypatch.setattr(main, "shift_pressed", lambda: shift[0])
    look = lambda: log.append(state.regions[0].bbox)
    toggle = lambda: shift.append(not shift.pop())
    run_main(monkeypatch, [0x270000, look, ord("u"), toggle, 0x260000, look, ord("u"), toggle,
                           65361, look, ord("u"), ord("t"), 0x270000, look, ord("t")])
    assert log == [(400 + STEP, 200, 800 + STEP, 500), (400, 200 - STEP // 2, 800, 500 + STEP // 2),
                   (400 - STEP, 200, 800 - STEP, 500), BOX]  # sonuncusu ORB PASS: yok sayılır


def test_help_mentions_region_editing():
    title, gestures, keys_title, keys = hud.help_lines(False)
    text = " ".join((title, *gestures, keys_title, *keys))
    assert text.isascii()
    assert all(part in text for part in ("shape/move/resize", "MOVE button", "RESIZE button", "MOUSE", "corner/side handle", "SHIFT+corner",
                                         "SHIFT+WHEEL: width", "CTRL+WHEEL: height", "SHIFT+ARROWS", "ENTER"))
