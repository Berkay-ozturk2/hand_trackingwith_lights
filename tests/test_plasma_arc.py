"""İki el arası plazma arkı (effects/plasma_arc.py) ve Q/X tuşları: kamerasız testler."""
import numpy as np
import pytest

import config
import hud
import main
from audio import AudioState
from detector import ControlState, Gesture, GestureStateMachine, HandState
from effects import ButterflyParticleSystem, LightOrbSystem, OrbState, PlasmaArcSystem
from lighting import VirtualLightingEngine
from test_shortcut_bar import Windows, run_main

W, H, DT = config.FRAME_WIDTH, config.FRAME_HEIGHT, 1 / 30
HOLD = round(config.PLASMA_HOLD_SECONDS / DT) + 1  # tutma süresini aşan kare sayısı


def hand(hand_id, x, y=360.0, kind="open"):
    """Avuç merkezi (x, y) olan el; kıskaç ucu avucun 80 piksel üstündedir."""
    points = np.full((21, 2), (x, y), np.float32)
    points[[4, 8]] = (x, y - 80)
    pinch = kind == "pinch"
    count = {"open": 5, "pinch": 1, "fist": 0}[kind]
    return HandState(finger_count=count, fingers=(count == 5, count > 0) + (count == 5,) * 3,
                     pinch_ratio=0.1 if pinch else 1.0, points=points, reference=100.0,
                     is_pinching=pinch, finger_gap=0.5, is_fingers_together=False,
                     is_fingers_spread=count == 5, hand_id=hand_id)


def pair(gap=400, **kwargs):
    return [hand(1, W / 2 - gap / 2, **kwargs), hand(2, W / 2 + gap / 2, **kwargs)]


def sound(beat_id=1, bass=0.0):
    return AudioState(bass=bass, beat_id=beat_id, available=True)


def running(hands, control=None, audio=None, frames=20):
    arc = PlasmaArcSystem()
    arc.toggle()
    step(arc, hands, control, audio, frames)
    return arc


def step(arc, hands, control=None, audio=None, frames=1):
    for _ in range(frames):
        arc.update(DT, control or ControlState(), hands, audio)


def light_of(arc, value=0):
    frame = np.full((H, W, 3), value, np.uint8)
    arc.draw(frame)
    return frame.astype(int) - value


# --- Ark ve el sayısı ------------------------------------------------------------------------------

def test_is_off_by_default():
    arc = PlasmaArcSystem()
    step(arc, pair(), frames=20)
    assert not arc.enabled and arc.light_source is None and not light_of(arc).any()


@pytest.mark.parametrize("orb_mode", [True, False])
def test_two_hands_light_the_area_between_palms(orb_mode):
    light = light_of(running(pair(), ControlState(orb_mode=orb_mode)))
    lit = light.max(axis=2) > 30
    assert lit[:, W // 2 - 190:W // 2 + 190].any(axis=0).all()  # hat iki el arasında kesintisiz
    rows, columns = np.nonzero(light.any(axis=2))
    reach = config.PLASMA_MAX_SWING + 4 * config.PLASMA_CONTACT_RADIUS
    assert columns.min() > W / 2 - 200 - reach and columns.max() < W / 2 + 200 + reach
    assert rows.min() > 360 - reach and rows.max() < 360 + reach
    assert light.max() > 230  # beyaz-sıcak çekirdek


@pytest.mark.parametrize("hands", [[], [hand(1, 440)]])
def test_fades_out_safely_with_fewer_than_two_hands(hands):
    arc = running(pair())
    step(arc, hands)
    assert 0.0 < arc.level < 1.0 and light_of(arc).any()  # bir anda kesilmez
    step(arc, hands, frames=30)
    assert arc.enabled and arc.level == 0.0 and arc.light_source is None
    assert not light_of(arc).any()
    step(arc, pair(), frames=10)  # eller dönünce kendiliğinden kurulur
    assert arc.level > 0.5


def test_starting_without_hands_and_drawing_at_the_edges():
    for hands in ([], [hand(1, 300)], [hand(1, -60, -40), hand(2, W - 300, H + 50)], pair(0)):
        arc = running(hands, audio=sound(bass=1.0))
        step(arc, hands, audio=sound(2, 1.0))
        frame = np.zeros((H, W, 3), np.uint8)
        arc.draw(frame)
        assert frame.shape == (H, W, 3) and frame.dtype == np.uint8


def test_keeps_the_same_two_hands_when_order_changes():
    hands = pair() + [hand(3, 640, 100), hand(4, 700, 100)]
    arc = running(hands)
    ends = arc._ends.copy()
    step(arc, hands[::-1])
    np.testing.assert_allclose(arc._ends, ends)


def test_lights_off_hides_the_arc_only_in_lighting():
    for orb_mode in (True, False):
        control = ControlState(orb_mode=orb_mode)
        arc = running(pair(), control)
        control.lights_off = True
        step(arc, pair(), control, frames=30)
        assert light_of(arc).any() == orb_mode


# --- Mesafe ----------------------------------------------------------------------------------------

def test_arc_weakens_with_distance_and_breaks_with_sparks():
    near, normal, far = (running(pair(gap)) for gap in
                         (150, config.PLASMA_MAX_DIST, 0.9 * config.PLASMA_BREAK_DIST))
    assert near.level > normal.level > 2 * far.level > 0
    thick = [(light_of(arc).max(axis=2)[:, W // 2 - 60:W // 2 + 60] > 60).sum() for arc in (near, normal, far)]
    assert thick[0] > thick[1] > 1.5 * thick[2]  # uzadıkça incelir
    count = len(far.sparks)
    step(far, pair(1.05 * config.PLASMA_BREAK_DIST))
    assert len(far.sparks) >= count + 10
    step(far, pair(1.05 * config.PLASMA_BREAK_DIST), frames=30)
    assert far.level == 0.0 and not far.sparks and not light_of(far).any()


def test_losing_a_hand_is_not_a_break():
    arc = running(pair())
    step(arc, [hand(1, 440)])
    assert not arc.sparks


# --- Ses -------------------------------------------------------------------------------------------

def test_new_beat_strikes_once():
    arc = running(pair(), audio=sound(7))
    assert not arc.branches and arc.flash == 0.0  # açılışta görülen eski sayaç vuruş değildir
    calm = light_of(arc).sum()
    step(arc, pair(), audio=sound(8))
    first = list(arc.branches)
    assert 2 <= len(first) <= 4 and arc.flash > 0.5
    assert light_of(arc).sum() > 1.15 * calm
    flash = arc.flash
    step(arc, pair(), audio=sound(8))
    assert all(a is b for a, b in zip(arc.branches, first, strict=True)) and arc.flash < flash
    step(arc, pair(), audio=sound(8), frames=30)
    assert not arc.branches and arc.flash < 0.01


def test_beat_without_an_arc_is_not_kept_for_later():
    arc = running([], audio=sound(1))
    step(arc, [], audio=sound(2))
    step(arc, pair(), audio=sound(2), frames=5)
    assert not arc.branches


def test_bass_widens_the_swing():
    def swing(bass):
        arc = running(pair(), audio=sound(bass=bass))
        return np.mean([(step(arc, pair(), audio=sound(bass=bass)),
                         np.abs(arc._strands()[0][:, 1] - 360).mean())[1] for _ in range(60)])

    assert swing(1.0) > 1.5 * swing(0.0)


# --- Çevre ışığı -----------------------------------------------------------------------------------

def test_light_source_sits_between_the_hands():
    arc = PlasmaArcSystem()
    assert arc.light_source is None
    arc.toggle()
    hands = [hand(1, 400, 300), hand(2, 700, 500)]
    values = []
    for _ in range(30):
        step(arc, hands)
        x, y, color, intensity, portal, pulse = arc.light_source
        assert (x, y) == pytest.approx((550, 400)) and (portal, pulse) == (0.0, 0.0)
        assert len(color) == 3 and all(0 <= c <= 255 for c in color) and 0 < intensity <= 1.4
        values.append(intensity)
    assert np.ptp(values[15:]) > 0.01  # titreşir
    arc.toggle()
    step(arc, hands, frames=30)
    assert arc.light_source is None


def scene(orb, arc, hands, control=None):
    lights, engine = [], VirtualLightingEngine()
    real = engine.apply
    engine.apply = lambda *args: (lights.append(args[4]), real(*args))[1]
    output = main.render_scene(engine, orb, ButterflyParticleSystem(), np.full((H, W, 3), 60, np.uint8),
                               control or ControlState(orb_mode=True), hands, DT, plasma=arc)
    return output, lights[0]


def test_scene_lights_the_face_and_orb_has_priority():
    arc = running(pair(), ControlState(orb_mode=True))
    arc.draw = lambda frame: None  # yalnızca çevre ışığı ölçülsün
    output, light = scene(LightOrbSystem(), arc, pair())
    assert light == arc.light_source
    dark, none = scene(LightOrbSystem(), PlasmaArcSystem(), pair())
    assert none is None
    middle = np.s_[320:400, W // 2 - 40:W // 2 + 40]
    assert output[middle].mean() > dark[middle].mean() + 20
    orb = LightOrbSystem()
    orb.enabled, orb.state, orb.pos, orb.intensity = True, OrbState.FLYING, (300.0, 200.0), 1.0
    _, light = scene(orb, arc, pair())
    assert light == orb.light_source


# --- Eller serbest açma / kapama -------------------------------------------------------------------

def test_double_pinch_opens_and_fist_closes_in_orb_mode():
    control, arc = ControlState(orb_mode=True), PlasmaArcSystem()
    step(arc, pair(kind="pinch"), control, frames=HOLD - 4)
    assert not arc.enabled
    step(arc, pair(kind="pinch"), control, frames=4)
    assert arc.enabled
    step(arc, pair(kind="pinch"), control, frames=20)
    np.testing.assert_allclose(arc._ends[:, 1], 280, atol=1)  # uçlar kıskaç uçlarında
    step(arc, pair(), control, frames=30)
    np.testing.assert_allclose(arc._ends[:, 1], 360, atol=1)  # el açılınca avuca kayar
    fist = [hand(1, 440, kind="fist"), hand(2, 840)]
    step(arc, fist, control, frames=HOLD - 4)
    assert arc.enabled
    step(arc, fist, control, frames=4)
    assert not arc.enabled


def test_one_pinch_or_interrupted_pinch_does_not_open():
    control, arc = ControlState(orb_mode=True), PlasmaArcSystem()
    step(arc, [hand(1, 440, kind="pinch"), hand(2, 840)], control, frames=60)
    for _ in range(4):
        step(arc, pair(kind="pinch"), control, frames=HOLD - 4)
        step(arc, pair(), control)
    assert not arc.enabled


def test_closing_while_pinching_needs_a_new_pinch():
    control, arc = ControlState(orb_mode=True), PlasmaArcSystem()
    step(arc, pair(kind="pinch"), control, frames=HOLD)
    arc.close()
    step(arc, pair(kind="pinch"), control, frames=60)
    assert not arc.enabled
    step(arc, pair(), control)
    step(arc, pair(kind="pinch"), control, frames=HOLD)
    assert arc.enabled


def test_lighting_gestures_do_not_open_or_close():
    arc = PlasmaArcSystem()
    step(arc, pair(kind="pinch"), frames=60)
    assert not arc.enabled
    arc.toggle()
    step(arc, pair(kind="fist"), frames=60)
    assert arc.enabled


@pytest.mark.parametrize("arc_on", [True, False])
def test_two_hand_pinch_still_draws_a_region_in_lighting(clock, arc_on):
    machine = GestureStateMachine(clock=clock)
    machine.state.locked = False
    arc = PlasmaArcSystem()
    if arc_on:
        arc.toggle()
    hands = [hand(1, 400, 300, "pinch"), hand(2, 800, 600, "pinch")]
    progress = []
    for _ in range(round((config.ROI_HOLD_SECONDS + 1.0) / DT)):
        clock.advance(DT)
        control = machine.update(hands, (W, H))
        step(arc, hands, control)
        progress.append(control.framing_progress)
        if control.regions:
            break
    assert max(progress) > 0.5 and control.gesture is Gesture.PINCH_PAIR
    assert len(control.regions) == 1 and arc.enabled is arc_on
    np.testing.assert_allclose(control.regions[0].bbox, (400, 220, 800, 520), atol=2)


# --- Tuşlar ve yazılar -----------------------------------------------------------------------------

@pytest.mark.parametrize("args", [[], ["--orb"]])
def test_q_toggles_in_both_modes_and_x_closes_in_orb(monkeypatch, args):
    arc, seen = PlasmaArcSystem(), []
    monkeypatch.setattr(main, "PlasmaArcSystem", lambda: arc)
    look = lambda: seen.append(arc.enabled)
    run_main(monkeypatch, [look, ord("q"), look, ord("Q"), look, ord("q"), ord("x"), look], args, Windows())
    assert seen == [False, True, False, not args]


def test_arc_reaches_the_virtual_camera(monkeypatch):
    sent, _, _ = run_main(monkeypatch, [255, ord("q")] + [255] * 12, ["--virtual-cam"], Windows(), pair())
    middle = np.s_[200:520, W // 2 - 40:W // 2 + 40]
    assert {frame.shape for frame in sent} == {(H, W, 3)}
    assert sent[-1][middle].max() > sent[0][middle].max() + 60


@pytest.mark.parametrize("orb_mode", [True, False])
def test_bar_and_help_texts(orb_mode):
    def labels(**flags):
        groups = hud.shortcut_items(ControlState(orb_mode=orb_mode), **flags)
        return [item for group in groups for item in group]

    assert not [text for text, _ in labels() if text.startswith("Q:")]
    assert set(labels(arc_on=True)) - set(labels()) == {("Q:Arc", True)}
    title, gestures, keys_title, keys = hud.help_lines(orb_mode)
    assert any(line.startswith("Q: plasma arc") for line in keys)
    assert any("PLASMA ARC" in line for line in gestures) == orb_mode
    assert "".join((title, keys_title, *gestures, *keys)).isascii()
