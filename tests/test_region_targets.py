"""Arka plan ışığı ile bölgelerin bağımsızlığı ve düzenleme hedefi (BG / Reg #N): kamerasız testler."""
import cv2
import numpy as np
import pytest

import config
import hud
import main
from detector import ControlState, Gesture, GestureStateMachine
from lighting import VirtualLightingEngine
from test_light_paint import hand
from test_region_edit import H, W, drag, feed, pair, path, region
from test_shortcut_bar import Windows, record_text, run_main

LEFT, RIGHT = (200, 250, 480, 550), (800, 250, 1080, 550)
CENTERS = {"left": np.s_[370:430, 310:370], "right": np.s_[370:430, 910:970]}
FAR = np.s_[:, 610:670]  # iki bölgenin yumuşak kenarlarından da uzak şerit
SETTLE = 60  # EMA geçişlerinin bittiği kare sayısı
CINEMA, NEON = 2, 3


@pytest.fixture
def instant(monkeypatch):
    """Işık geçişleri tek karede biter: kalıcı görünüm az kareyle ölçülür."""
    for name in ("EMA_MODE", "EMA_DIMMER", "EMA_ROI", "EMA_BLUR", "EMA_SPOT_INTENSITY"):
        monkeypatch.setattr(config, name, 1.0)


def frame(value=140):
    return np.full((H, W, 3), value, np.uint8)


def person():
    mask = np.zeros((H // config.MASK_SCALE, W // config.MASK_SCALE), np.float32)
    cv2.ellipse(mask, (160, 180), (70, 110), 0, 180, 360, 1.0, -1)
    return cv2.GaussianBlur(mask, (5, 5), 0)


def shine(control, engine=None, frames=2, **kwargs):
    engine = engine or VirtualLightingEngine()
    for _ in range(frames):
        output = engine.apply(frame(), control, **kwargs)
    return output


def machine_with(clock, selected=0):
    """Cinema Night arka plan, solda yeşil #1, sağda Neon Purple #2."""
    machine = GestureStateMachine(clock=clock)
    state = machine.state
    state.locked, state.mode_index = False, CINEMA
    state.regions = [region(LEFT, 1, custom_rgb=(30, 255, 60), brightness=0.8), region(RIGHT, 2)]
    state.regions[1].mode = config.MODES[NEON]
    state.selected_region_idx = selected
    return machine


def background(state):
    return state.mode_index, state.custom_rgb, state.dimmer


def settings(item):
    return item.mode, item.custom_rgb, item.brightness


# --- Işık: arka plan ve bölgeler -------------------------------------------------------------------

@pytest.mark.parametrize("extra", [{}, {"bokeh": "STRONG"}])
@pytest.mark.parametrize("mask", [None, person()], ids=["maskesiz", "kisili"])
def test_background_light_stays_outside_regions(instant, extra, mask):
    alone = shine(ControlState(mode_index=CINEMA, dimmer=0.7, **extra), person_mask=mask)
    control = ControlState(mode_index=CINEMA, dimmer=0.7, regions=[region(LEFT, custom_rgb=(255, 0, 0))], **extra)
    lit = shine(control, person_mask=mask)
    np.testing.assert_array_equal(lit[:, 700:], alone[:, 700:])
    assert np.abs(lit[:, 1000:].astype(int) - 140).mean() > 20  # ham kamera değil
    assert np.abs(lit[CENTERS["left"]].astype(int) - alone[CENTERS["left"]]).mean() > 20


def test_region_replaces_the_background_light(instant):
    """Bölgenin içi, aynı ayar tüm kareye verilmiş gibi görünür: arka planla çarpılmaz, toplanmaz."""
    inside = region(LEFT, custom_rgb=(255, 120, 40), brightness=0.6)
    lit = shine(ControlState(mode_index=NEON, dimmer=0.3, regions=[inside]))
    alone = shine(ControlState(custom_rgb=(255, 120, 40), dimmer=0.6))
    np.testing.assert_allclose(lit[CENTERS["left"]], alone[CENTERS["left"]], atol=2)


@pytest.mark.parametrize("change", ["disable", "delete"])
def test_disabled_or_deleted_region_shows_the_background(instant, change):
    engine, control = VirtualLightingEngine(), ControlState(mode_index=CINEMA, regions=[region(LEFT)])
    control.regions[0].custom_rgb = (255, 0, 0)
    shine(control, engine)
    if change == "disable":
        control.regions[0].enabled = False
    else:
        control.regions = []
    np.testing.assert_array_equal(shine(control, engine), shine(ControlState(mode_index=CINEMA)))
    assert not engine.layers


def test_new_region_fades_in_over_the_background():
    engine, control = VirtualLightingEngine(), ControlState(mode_index=CINEMA)
    before = shine(control, engine, SETTLE)
    control.regions = [region(LEFT, custom_rgb=(255, 0, 0))]
    first, last = shine(control, engine, 1), shine(control, engine, SETTLE)
    step, total = (np.abs(image[CENTERS["left"]].astype(int) - before[CENTERS["left"]]).mean()
                   for image in (first, last))
    assert 0 < step < 0.5 * total
    np.testing.assert_allclose(first[FAR], before[FAR], atol=1)


def test_lights_off_covers_regions_too(instant):
    dark = shine(ControlState(lights_off=True))
    control = ControlState(lights_off=True, regions=[region(LEFT, custom_rgb=(255, 0, 0)), region(RIGHT, 2)])
    np.testing.assert_allclose(shine(control), dark, atol=1)
    assert dark.mean() < 0.6 * 140


def test_spot_also_works_outside_regions(instant):
    control = ControlState(mode_index=CINEMA, regions=[region(LEFT)])
    plain = shine(control)
    control.spot_active, control.spot_center, control.spot_radius = True, (1100, 400), 90
    assert shine(control)[400, 1100].mean() > plain[400, 1100].mean() + 20


# --- Hedef: ayarlar yalnızca seçileni değiştirir ---------------------------------------------------

def set_wheel_color(machine):
    """Renk tekeri: bitişik elin yanında işaret parmağı renk seçer."""
    palm, pointer = hand(300, 400, "open"), hand(330, 440, hand_id=2)
    machine._update_wheel([palm, pointer], (W, H))


CHANGES = {"N": lambda m, c: m.cycle_mode(), "-": lambda m, c: m.adjust_dimmer(-0.3),
           "teker": lambda m, c: set_wheel_color(m), "parmak": lambda m, c: m._dim(0.5),
           "zafer": lambda m, c: (setattr(m, "_fired", False), m._trigger(Gesture.VICTORY))}


@pytest.mark.parametrize("change", CHANGES)
def test_selected_region_changes_alone(clock, instant, change):
    machine = machine_with(clock, selected=0)
    state, engine = machine.state, VirtualLightingEngine()
    before, base, other = shine(state, engine), background(state), settings(state.regions[1])
    mine = settings(state.regions[0])
    CHANGES[change](machine, clock)
    after = shine(state, engine)
    assert settings(state.regions[0]) != mine
    assert background(state) == base and settings(state.regions[1]) == other
    np.testing.assert_array_equal(after[:, 610:], before[:, 610:])  # arka plan ve #2 birebir
    assert np.abs(after[CENTERS["left"]].astype(int) - before[CENTERS["left"]]).mean() > 4
    machine.undo()
    assert settings(state.regions[0]) == mine and state.selected_region_id == 1


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("way", ["0", "click"])
def test_background_changes_alone(clock, instant, way, change):
    machine = machine_with(clock, selected=1)
    state, engine = machine.state, VirtualLightingEngine()
    before, base = shine(state, engine), background(state)
    regions = [settings(item) for item in state.regions]
    if way == "0":
        machine.select_background()
    else:
        drag(machine, (640, 100))
    assert state.selected_region_id is None
    CHANGES[change](machine, clock)
    after = shine(state, engine)
    assert background(state) != base and [settings(item) for item in state.regions] == regions
    for area in CENTERS.values():
        np.testing.assert_allclose(after[area], before[area], atol=1)
    assert np.abs(after[FAR].astype(int) - before[FAR]).mean() > 4


def test_dimming_two_targets_in_a_row_is_two_undo_steps(clock):
    machine = machine_with(clock, selected=0)
    machine.adjust_dimmer(-0.2)
    machine.select_background()
    machine.adjust_dimmer(-0.2)
    state = machine.state
    assert (state.dimmer, state.regions[0].brightness) == pytest.approx((0.8, 0.6))
    machine.undo()
    assert (state.dimmer, state.regions[0].brightness) == pytest.approx((1.0, 0.6))


# --- Hedef seçimi ----------------------------------------------------------------------------------

def test_tab_visits_the_background_and_every_region(clock):
    machine = machine_with(clock, selected=None)
    seen = []
    for _ in range(6):
        machine.cycle_region()
        seen.append(machine.state.selected_region_id)
    assert seen == [1, 2, None, 1, 2, None]
    machine.state.regions = []
    machine.cycle_region()
    assert machine.state.selected_region_id is None


def test_delete_needs_a_selected_region(clock):
    machine = machine_with(clock, selected=None)
    machine.delete_region()
    assert len(machine.state.regions) == 2 and machine.notice and not machine.undo()
    machine.select_region(1)
    machine.delete_region()
    assert [item.id for item in machine.state.regions] == [2]


def test_drawn_region_is_selected_and_background_is_kept(clock):
    machine = machine_with(clock, selected=None)
    state = machine.state
    state.dimmer, base = 0.7, (CINEMA, None, 0.7)
    machine._add_region((520, 60, 760, 200))
    assert state.selected_region_id == state.editing_region_id == 3
    assert settings(state.regions[2]) == (config.MODES[CINEMA], None, 0.7)  # arka planın ayarıyla başlar
    machine.cycle_mode()
    machine.adjust_dimmer(0.1)
    assert background(state) == base


def test_click_selects_region_or_background(clock):
    machine = machine_with(clock, selected=None)
    assert drag(machine, (940, 400)).selected_region_id == 2
    assert drag(machine, (300, 400)).selected_region_id == 1
    machine.state.editing_region_id = 1
    state = drag(machine, (640, 650))
    assert (state.selected_region_id, state.editing_region_id) == (None, None)
    assert not machine.undo()  # seçim değiştirmek geri alma adımı değildir


def test_click_on_a_toolbar_button_keeps_the_selection(clock):
    machine = machine_with(clock, selected=0)
    machine.state.editing_region_id = 1
    machine.update([], (W, H))
    x1, y1, x2, y2 = machine.state.toolbar_rects[2]
    assert drag(machine, ((x1 + x2) // 2, (y1 + y2) // 2)).editing_region_id == 1


def test_finger_held_on_empty_space_selects_the_background(clock):
    machine = machine_with(clock, selected=0)
    state = machine.state
    state.editing_region_id = 1
    feed(machine, clock, path((640, 420), (640, 420), "index"), 1.5)
    assert (state.selected_region_id, state.editing_region_id) == (None, None)
    assert state.dimmer == 1.0  # yalnızca duran parmak arka planın parlaklığını değiştirmez


def test_keys_in_the_main_loop(monkeypatch):
    machine, seen = main.GestureStateMachine(), []
    state = machine.state
    state.regions = [region(LEFT, 1), region(RIGHT, 2)]
    monkeypatch.setattr(main, "GestureStateMachine", lambda: machine)
    look = lambda: seen.append(state.selected_region_id)
    run_main(monkeypatch, [ord("2"), look, ord("0"), ord("n"), ord("-"), look, main.TAB, look, main.TAB, look,
                           main.TAB, look, ord("1"), ord("t"), ord("0"), look], windows=Windows())
    assert seen == [2, None, 1, 2, None, 1]  # Işık Paslaşma'da 0 yok sayılır
    assert (state.mode_index, state.dimmer) == (1, pytest.approx(0.9))
    assert all(settings(item) == settings(region()) for item in state.regions)


def test_hud_names_the_target(monkeypatch):
    drawn = record_text(monkeypatch)
    control = ControlState(locked=False, mode_index=CINEMA, dimmer=0.8, regions=[region(LEFT)])
    control.regions[0].custom_rgb, control.regions[0].brightness = (255, 0, 0), 0.46
    hud.draw_hud(frame(), 30.0, control)
    control.selected_region_idx = 0
    hud.draw_hud(frame(), 30.0, control)
    titles = [text for text, _, _ in drawn if "|" in text and "%" in text]
    assert titles[0].endswith("BG | Cinema Night | 80%") and titles[1].endswith("Reg #1 | RGB | 46%")
    assert all(text.isascii() for text in titles)


def test_help_explains_targets_and_wheel():
    text = " ".join(hud.help_lines(False)[3])
    assert text.isascii()
    assert all(part in text for part in ("0: background", "CLICK on empty area", "WHEEL on region: resize"))
