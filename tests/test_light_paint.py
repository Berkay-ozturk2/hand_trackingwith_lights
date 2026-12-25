"""Işıkla çizim (effects/light_paint.py), çizerken hareket ayrımı ve W/X/U tuşları: kamerasız testler."""
import numpy as np
import pytest

import config
import hud
import main
from audio import AudioState
from detector import ControlState, Gesture, GestureStateMachine, HandState
from effects import ButterflyParticleSystem, LightOrbSystem, LightPaintSystem, PlasmaArcSystem
from lighting import VirtualLightingEngine
from test_shortcut_bar import SIZES, Windows, record_text, run_main

W, H, DT = config.FRAME_WIDTH, config.FRAME_HEIGHT, 1 / 30
POSES = {"index": (False, True, False, False, False), "open": (True,) * 5, "fist": (False,) * 5}


def hand(x, y, kind="index", hand_id=1, pinch_ratio=1.0):
    points = np.full((21, 2), (x, y + 120), np.float32)
    points[8] = (x, y)
    fingers = POSES[kind]
    return HandState(finger_count=sum(fingers), fingers=fingers, pinch_ratio=pinch_ratio, points=points,
                     reference=100.0, is_pinching=False, finger_gap=0.5, is_fingers_together=False,
                     is_fingers_spread=kind == "open", hand_id=hand_id)


def control_for(mode="HOLD", **fields):
    return ControlState(paint_mode=mode, **fields)


def stroke(paint, control, start=(300, 300), end=(600, 300), frames=15, lift=True, **kwargs):
    """Parmağı start'tan end'e yürütür; lift: ardından avuç açılır."""
    for t in np.linspace(0.0, 1.0, frames):
        x, y = np.array(start) + t * np.subtract(end, start)
        paint.update(DT, control, [hand(x, y, **kwargs)])
    if lift:
        paint.update(DT, control, [hand(*end, "open")])


def wait(paint, control, seconds):
    for _ in range(round(seconds / DT)):
        paint.update(DT, control, [])


def drawn(paint, value=0):
    frame = np.full((H, W, 3), value, np.uint8)
    paint.draw(frame)
    return frame.astype(int) - value


# --- Kalem -----------------------------------------------------------------------------------------

def test_index_draws_and_other_pose_starts_a_new_stroke():
    paint, control = LightPaintSystem(), control_for()
    stroke(paint, control, lift=False)
    assert paint.drawing and len(paint.strokes) == 1
    points = np.array(paint.strokes[0].points)
    assert len(points) > 8 and (np.diff(points[:, 0]) > 0).all() and np.allclose(points[:, 1], 300)
    paint.update(DT, control, [hand(600, 300, "open")])
    assert not paint.drawing
    stroke(paint, control, (300, 500), (600, 500))
    assert len(paint.strokes) == 2
    first, second = (np.array(s.points) for s in paint.strokes)
    assert np.allclose(first[:, 1], 300) and np.allclose(second[:, 1], 500)  # aralarında bağ yok


def test_lost_hand_and_tracking_jump_cut_the_stroke():
    paint, control = LightPaintSystem(), control_for()
    stroke(paint, control, lift=False)
    paint.update(DT, control, [])
    assert not paint.drawing
    stroke(paint, control, (200, 500), (400, 500), lift=False)
    stroke(paint, control, (400 + config.PAINT_MAX_JUMP + 50, 500), (1000, 500))
    assert len(paint.strokes) == 3
    light = drawn(paint).max(axis=2)
    assert not light[500, 470:600].any()  # sıçranan boşluk çizilmedi


def test_only_one_hand_holds_the_pen():
    paint, control = LightPaintSystem(), control_for()
    for x in range(300, 500, 15):
        hands = [hand(x, 300, hand_id=1), hand(x, 600, hand_id=2)]
        paint.update(DT, control, hands if x % 2 else hands[::-1])
    assert len(paint.strokes) == 1
    assert np.ptp([p[1] for p in paint.strokes[0].points]) == 0


def test_short_twitches_are_not_strokes():
    paint, control = LightPaintSystem(), control_for()
    for _ in range(3):
        paint.update(DT, control, [hand(300, 300)])
        paint.update(DT, control, [hand(300, 300, "fist")])
    assert not paint.strokes and not paint.has_strokes and not paint.undo_stroke()


def test_fast_lines_are_thinner():
    def width(frames):
        paint = LightPaintSystem()
        stroke(paint, control_for(), (200, 300), (1000, 300), frames)
        return np.median([p[2] for p in paint.strokes[0].points])

    slow, fast = width(90), width(10)
    assert config.PAINT_WIDTH_FAST <= fast < 0.7 * slow <= config.PAINT_WIDTH_SLOW


def test_color_follows_light_or_palette():
    paint = LightPaintSystem()
    red = control_for(custom_rgb=(255, 0, 0))
    stroke(paint, red)
    blue, green, r = paint.strokes[0].color
    assert r > 200 and blue < 100 and green < 100
    for y in (400, 500):  # doğal ışık: her çizgide sıradaki palet rengi
        stroke(paint, control_for(), (300, y), (600, y))
    assert not np.array_equal(paint.strokes[1].color, paint.strokes[2].color)
    np.testing.assert_array_equal(paint.strokes[0].color, (blue, green, r))  # eski çizginin rengi değişmez


# --- Modlar, geri alma, sınırlar -------------------------------------------------------------------

def test_mode_order():
    control = ControlState()
    assert control.paint_mode == "OFF" and not control.painting
    assert [control.cycle_paint() for _ in range(3)] == ["FADE", "HOLD", "OFF"]


def test_fade_disappears_smoothly_and_hold_stays():
    light = {}
    for mode in ("FADE", "HOLD"):
        paint, control = LightPaintSystem(), control_for(mode)
        stroke(paint, control)
        light[mode] = [drawn(paint).sum()]
        for _ in range(4):
            wait(paint, control, config.PAINT_FADE_SECONDS / 4)
            light[mode].append(drawn(paint).sum())
        wait(paint, control, 0.2)
        assert bool(paint.strokes) == (mode == "HOLD")
    fade, hold = light["FADE"], light["HOLD"]
    assert fade[0] > 0 and fade[1] > fade[2] > fade[3] > fade[4] and fade[4] < 0.02 * fade[0]
    assert len(set(hold)) == 1


def test_resting_finger_in_fade_keeps_working():
    paint, control = LightPaintSystem(), control_for("FADE")
    stroke(paint, control, lift=False)
    for _ in range(round(1.5 * config.PAINT_FADE_SECONDS / DT)):
        paint.update(DT, control, [hand(600, 300)])
        drawn(paint)
    stroke(paint, control, (600, 300), (700, 300), lift=False)
    assert paint.drawing and drawn(paint)[300, 680].max() > 100


def test_switching_to_hold_freezes_and_off_erases():
    paint, control = LightPaintSystem(), control_for("FADE")
    stroke(paint, control)
    wait(paint, control, 2.0)
    before = drawn(paint)
    control.paint_mode = "HOLD"
    wait(paint, control, 5.0)
    np.testing.assert_array_equal(drawn(paint), before)
    control.paint_mode = "OFF"
    wait(paint, control, DT)
    assert not paint.strokes and not drawn(paint).any()


def test_undo_and_clear():
    paint, control = LightPaintSystem(), control_for()
    for y in (200, 300, 400):
        stroke(paint, control, (300, y), (600, y))
    drawn(paint)  # önbellek dolu
    assert paint.undo_stroke()
    light = drawn(paint).max(axis=2)
    assert light[200, 450] and light[300, 450] and not light[400, 450]
    stroke(paint, control, (300, 500), (600, 500), lift=False)
    assert paint.undo_stroke() and not paint.drawing and len(paint.strokes) == 2  # süren çizgi de geri alınır
    paint.clear()
    assert not paint.has_strokes and not drawn(paint).any() and not paint.undo_stroke()


def test_points_and_strokes_are_limited():
    paint, control = LightPaintSystem(), control_for()
    for k in range(config.PAINT_MAX_POINTS + 300):  # tek, kesintisiz çizgi
        angle = k * 0.1
        paint.update(DT, control, [hand(640 + 200 * np.cos(angle), 360 + 200 * np.sin(angle))])
    assert len(paint.strokes) == 1 and len(paint.strokes[0].points) == config.PAINT_MAX_POINTS
    paint.clear()
    for k in range(config.PAINT_MAX_STROKES + 5):
        stroke(paint, control, (300, 100 + 5 * k), (400, 100 + 5 * k), 5)
    assert len(paint.strokes) == config.PAINT_MAX_STROKES
    assert paint.strokes[0].points[0][1] == 125  # en eskiler silindi


# --- Çizim -----------------------------------------------------------------------------------------

def test_off_changes_nothing():
    paint = LightPaintSystem()
    stroke(paint, control_for("OFF"))
    assert not paint.strokes and not drawn(paint, 90).any()


@pytest.mark.parametrize("mode", ["FADE", "HOLD"])
@pytest.mark.parametrize("value", [0, 200])
@pytest.mark.parametrize("lift", [True, False])
def test_only_the_stroke_box_changes(mode, value, lift):
    paint = LightPaintSystem()
    stroke(paint, control_for(mode), (300, 300), (600, 400), lift=lift)
    light = drawn(paint, value)
    rows, columns = np.nonzero(light.any(axis=2))
    pad = 2 * config.PAINT_TIP_RADIUS + config.PAINT_WIDTH_SLOW + 3.5 * config.PAINT_GLOW_SIGMA + 1
    assert columns.min() >= 300 - pad and columns.max() <= 600 + pad
    assert rows.min() >= 300 - pad and rows.max() <= 400 + pad
    assert light[350, 450].min() + value > 220  # beyaz-sıcak çekirdek


def test_edges_are_safe():
    paint, control = LightPaintSystem(), control_for()
    stroke(paint, control, (-80, -40), (120, 60))
    stroke(paint, control, (W - 60, H - 40), (W + 90, H + 60), lift=False)
    stroke(paint, control, (-300, -300), (-200, -300))
    assert drawn(paint).any()


def test_new_beat_brightens_once():
    paint, control = LightPaintSystem(), control_for()
    stroke(paint, control)
    beat = lambda number: AudioState(beat_id=number, available=True)
    paint.update(DT, control, [], beat(4))
    calm = drawn(paint).sum()
    paint.update(DT, control, [], beat(5))
    assert drawn(paint).sum() > 1.1 * calm
    flash = paint.flash
    paint.update(DT, control, [], beat(5))
    assert paint.flash < flash
    for _ in range(40):
        paint.update(DT, control, [], beat(5))
    assert drawn(paint).sum() == calm


def test_orb_mode_keeps_strokes_but_does_not_draw():
    paint, control = LightPaintSystem(), control_for()
    stroke(paint, control)
    before = drawn(paint)
    control.orb_mode = True
    stroke(paint, control, (300, 500), (600, 500))
    np.testing.assert_array_equal(drawn(paint), before)


def test_scene_draws_paint():
    paint, control = LightPaintSystem(), control_for()
    for x in range(300, 600, 20):
        output = main.render_scene(VirtualLightingEngine(), LightOrbSystem(), ButterflyParticleSystem(),
                                   np.full((H, W, 3), 60, np.uint8), control, [hand(x, 300)], DT, paint=paint)
    assert output[300, 400].min() > 200


# --- Hareket ayrımı --------------------------------------------------------------------------------

def unlocked(clock, mode):
    machine = GestureStateMachine(clock=clock)
    state = machine.state
    state.locked, state.paint_mode = False, mode
    state.regions = [config.RegionState(id=i, bbox=box, mode=config.MODES[0])
                     for i, box in ((1, (100, 100, 400, 400)), (2, (700, 100, 1000, 400)))]
    state.selected_region_idx = 0
    return machine


def run(machine, clock, make, seconds):
    seen = []
    for k in range(round(seconds / DT)):
        clock.advance(DT)
        state = machine.update(make(k), (W, H))
        seen.append((state.hover_progress, state.toolbar_progress, state.wheel_center))
    return seen


def test_painting_leaves_dimmer_and_region_focus_alone(clock):
    machine = unlocked(clock, "HOLD")
    state = machine.state
    pump = lambda k: [hand(850, 250, pinch_ratio=0.3 + 0.8 * (k // 5 % 2))]  # bölge 2 üstünde aç/kapa
    seen = run(machine, clock, pump, 3.0)
    assert (state.selected_region_idx, state.editing_region_id) == (0, None)
    assert [r.brightness for r in state.regions] == [1.0, 1.0] and state.dimmer == 1.0
    assert set(seen) == {(0.0, 0.0, None)}
    wheel = lambda k: [hand(500, 300), hand(900, 300, "open", hand_id=2)]
    assert set(run(machine, clock, wheel, 1.5)) == {(0.0, 0.0, None)} and state.custom_rgb is None
    assert not machine.undo()  # hiçbir ayar değişmedi

    state.paint_mode = "OFF"
    seen = run(machine, clock, pump, 3.0)
    assert state.selected_region_idx == 1 and state.editing_region_id == 2  # eski davranış
    assert max(hover for hover, _, _ in seen) > 0.5
    assert state.regions[1].brightness < 1.0


def test_toolbar_sleeps_while_painting_and_returns(clock):
    machine = unlocked(clock, "OFF")
    state = machine.state
    state.editing_region_id = 1
    run(machine, clock, lambda k: [], 0.1)
    x1, y1, x2, y2 = state.toolbar_rects[0]
    on_button = lambda k: [hand((x1 + x2) / 2, (y1 + y2) / 2)]
    state.paint_mode = "FADE"
    run(machine, clock, on_button, 3.0)
    assert state.toolbar_rects == () and state.editing_region_id == 1
    assert len(state.regions) == 2 and state.regions[0].enabled
    state.paint_mode = "OFF"
    run(machine, clock, on_button, 2.0)
    assert state.toolbar_rects and not (len(state.regions) == 2 and state.regions[0].enabled)


def test_other_gestures_still_work_while_painting(clock):
    machine = unlocked(clock, "HOLD")
    run(machine, clock, lambda k: [hand(640, 360, "open")], 1.0)
    assert machine.state.gesture is Gesture.OPEN and machine.state.spot_active


# --- Tuşlar ve yazılar -----------------------------------------------------------------------------

class Moving:
    """Her algılamada biraz ilerleyen işaret parmağı."""

    def __init__(self):
        self.x = 300

    def __iter__(self):
        self.x += 8
        return iter([hand(self.x, 300)])


def patched(monkeypatch):
    machine, paint, undone = main.GestureStateMachine(), LightPaintSystem(), []
    monkeypatch.setattr(machine, "undo", lambda: undone.append(True))
    monkeypatch.setattr(main, "GestureStateMachine", lambda: machine)
    monkeypatch.setattr(main, "LightPaintSystem", lambda: paint)
    return machine, paint, undone


def test_w_draws_to_the_virtual_camera_even_with_hidden_hud(monkeypatch):
    machine, paint, _ = patched(monkeypatch)
    sent, _, _ = run_main(monkeypatch, [ord("h"), 255, ord("w")] + [255] * 25, ["--virtual-cam"], Windows(),
                          Moving())
    assert machine.state.paint_mode == "FADE" and paint.has_strokes
    assert {frame.shape for frame in sent} == {(H, W, 3)}
    assert sent[-1][300].max() > sent[1][300].max() + 60


def test_x_and_u_edit_the_canvas_first(monkeypatch):
    machine, paint, undone = patched(monkeypatch)
    log = []

    def draw_two():
        for y in (200, 500):
            stroke(paint, machine.state, (300, y), (600, y))

    look = lambda: log.append((len(paint.strokes), len(undone)))
    run_main(monkeypatch, [ord("w"), ord("W"), draw_two, look, ord("u"), look, ord("U"), look, ord("u"), look,
                           draw_two, ord("x"), look, ord("w"), ord("u"), look], windows=Windows())
    assert log == [(2, 0), (1, 0), (0, 0), (0, 1), (0, 1), (0, 2)]


def test_x_in_orb_mode_clears_orb_arc_and_paint(monkeypatch):
    machine, paint, _ = patched(monkeypatch)
    arc, cleared, log = PlasmaArcSystem(), [], []
    monkeypatch.setattr(main, "PlasmaArcSystem", lambda: arc)
    monkeypatch.setattr(main.LightOrbSystem, "clear", lambda self: cleared.append(True))
    look = lambda: log.append((len(cleared), arc.enabled, len(paint.strokes)))
    run_main(monkeypatch, [ord("w"), ord("w"), lambda: stroke(paint, machine.state), ord("q"), ord("t"), look,
                           ord("x"), look, lambda: stroke(paint, machine.state), ord("X"), look, 255],
             windows=Windows())
    assert log[0] == (0, True, 1)  # mod değişince ark ve izler ekranda kalır
    assert log[1][0] == 1 and log[1][1:] == (False, 0)
    assert log[2][0] == 2 and log[2][2] == 0
    assert machine.state.orb_mode and machine.state.paint_mode == "HOLD"  # çizim modu değişmez


def test_bar_and_help_texts():
    labels = lambda control, **flags: [item for group in hud.shortcut_items(control, **flags) for item in group]
    plain = set(labels(ControlState()))
    assert set(labels(ControlState(), has_paint=True)) == plain
    assert set(labels(control_for("FADE"))) - plain == {("W:Fade", True)}
    assert set(labels(control_for("HOLD"), has_paint=True)) - plain == {("W:Hold", True), ("X:Clear", None)}
    assert not [t for t, _ in labels(control_for("HOLD", orb_mode=True), has_paint=True) if t.startswith("W:")]
    title, gestures, keys_title, keys = hud.help_lines(False)
    assert any(line.startswith("W: light paint OFF/FADE/HOLD") for line in keys)
    assert any("Light paint" in line for line in gestures)
    assert "".join((title, keys_title, *gestures, *keys)).isascii()


@pytest.mark.parametrize("size", SIZES)
def test_bar_fits_with_everything_on(monkeypatch, size):
    texts = record_text(monkeypatch)
    region = config.RegionState(id=1, bbox=(10, 10, 60, 60), mode=config.MODES[0])
    control = control_for("HOLD", regions=[region], selected_region_idx=0, bokeh="STRONG", locked=True)
    frame = np.zeros((size[1], size[0], 3), np.uint8)
    out = hud.append_shortcut_bar(frame, hud.shortcut_items(control, True, True, True, True, True,
                                                            "FIREFLY", True, True))
    for text, (x1, y1, x2, y2), _ in texts:
        assert text.isascii() and x1 >= 0 and x2 <= size[0] and y1 > size[1] and y2 <= out.shape[0]
