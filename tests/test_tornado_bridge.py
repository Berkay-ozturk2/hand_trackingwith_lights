"""İki elli Kristal Hortumu: başlatan el tabanda kalır, hortum diğer ele uzanır; eller açıldıkça
genişleyen huni, ortası geniş iki ucu dar köprüye dönüşür. Kamera/pencere açmaz."""
import os
import time

import numpy as np
import pytest

import config
from audio import AudioState
from detector import ControlState, HandState
from effects import LightOrbSystem, OrbState

W, H = config.FRAME_WIDTH, config.FRAME_HEIGHT
S = config.UI_SCALE
DT = 1 / 30


def hand(hand_id, x, y):
    points = np.tile(np.array([x, y], np.float32), (21, 1))
    points += np.linspace(-20, 20, 21, dtype=np.float32)[:, None]
    result = HandState(
        finger_count=5, fingers=(True,) * 5, pinch_ratio=1.0, points=points, reference=100.0,
        is_pinching=False, finger_gap=0.5, is_fingers_together=False, is_fingers_spread=False)
    result.hand_id, result.velocity = hand_id, (0.0, 0.0)
    return result


def tornado(x=640, y=400):
    """1 numaralı elin başlattığı hortum."""
    orb = LightOrbSystem()
    orb.enabled = True
    orb.state = OrbState.SWARM
    orb.crystals.burst((float(x), float(y)))
    orb._start_tornado(hand(1, x, y))
    return orb


def step(orb, hands, frames=50):
    for _ in range(frames):
        orb.update(DT, ControlState(), hands, (W, H))
    assert orb.state is OrbState.TORNADO


def gap(a, b):
    return float(np.hypot(*(np.asarray(a, float) - np.asarray(b, float))))


@pytest.mark.parametrize("other", [(640, 120), (640, 680), (1050, 400), (230, 400), (1000, 650)])
@pytest.mark.parametrize("reverse", [False, True])
def test_starting_hand_stays_base(other, reverse):
    orb = tornado()
    base, target = hand(1, 640, 400), hand(2, *other)
    step(orb, [target, base] if reverse else [base, target])
    crystals = orb.crystals
    assert gap(crystals._anchor, base.center) < 5
    assert gap(crystals._end_point(), target.center) < 10


def test_hands_crossing_vertically_do_not_flip_the_base():
    orb = tornado(640, 420)
    step(orb, [hand(1, 640, 420), hand(2, 900, 300)])
    previous = orb.crystals._anchor.copy()
    for y in np.linspace(420, 200, 20):  # taban eli diğerinin üstüne geçer
        step(orb, [hand(1, 640, y), hand(2, 900, 300)], 1)
        assert gap(orb.crystals._anchor, previous) < 30 * S
        previous = orb.crystals._anchor.copy()
    assert orb._vortex_hand == 1


def test_close_hands_make_a_widening_funnel():
    orb = tornado()
    step(orb, [hand(1, 640, 400), hand(2, 640, 200)])
    assert orb.crystals._bridge < 0.01
    low, high = orb.crystals._vortex_radius([0.05, 0.95])
    assert high > 2.5 * low


def test_far_hands_make_a_bridge_wide_in_the_middle():
    orb = tornado(300, 400)
    bridge = []
    for _ in range(50):
        step(orb, [hand(1, 300, 400), hand(2, 1000, 400)], 1)
        bridge.append(orb.crystals._bridge)
    crystals = orb.crystals
    assert crystals._bridge > 0.99
    assert np.diff([0.0] + bridge).max() < 0.35  # sıçramadan geçer
    base, middle, end = crystals._vortex_radius([0.05, 0.5, 0.95])
    assert middle > 1.8 * base and middle > 1.8 * end
    assert middle == pytest.approx(config.ORB_VORTEX_BRIDGE_R_MID, rel=0.02)
    # Parçaların gerçek konumları da aynı profili izler (yatay eksen: yarıçap y yönünde).
    side = np.abs(crystals._all_pos()[:, 1] - crystals._anchor[1])
    h = crystals._t_h
    assert side[(h > 0.35) & (h < 0.65)].mean() > 1.5 * side[(h < 0.12) | (h > 0.88)].mean()


def test_base_hand_loss_hands_over_and_single_hand_returns_to_cone():
    orb = tornado(300, 400)
    step(orb, [hand(1, 300, 400), hand(2, 1000, 400)])
    step(orb, [hand(2, 1000, 400)], 90)  # başlatan el kayboldu
    crystals = orb.crystals
    assert orb._vortex_hand == 2
    assert gap(crystals._anchor, hand(2, 1000, 400).center) < 5
    assert crystals._bridge < 0.01
    assert crystals._len == pytest.approx(config.ORB_VORTEX_HEIGHT, rel=0.03)
    assert abs(crystals._dirv[0]) < 0.05 and crystals._dirv[1] < 0


def test_vertical_axis_keeps_depth_tilt_on_screen_y():
    crystals = tornado().crystals
    crystals._bend[:] = 0.0
    point = crystals._axis_points(np.array([0.5], np.float32), np.array([7.0]), np.array([5.0]))[0]
    expected = crystals._anchor + [7.0, -0.5 * crystals._len + 5.0]
    assert point == pytest.approx(expected, abs=1e-3)


def test_reused_layer_buffer_does_not_leak_previous_frame():
    orb = tornado(300, 400)
    crystals = orb.crystals
    step(orb, [hand(1, 300, 400), hand(2, 1000, 400)])
    fresh = np.zeros((H, W, 3), np.uint8)
    crystals._layer_buf = None
    crystals.draw(fresh)
    crystals._layer_buf[:] = 255  # kirli tampon sonucu değiştirmemeli
    buffer = crystals._layer_buf
    reused = np.zeros((H, W, 3), np.uint8)
    crystals.draw(reused)
    assert crystals._layer_buf is buffer
    assert fresh.any() and np.array_equal(fresh, reused)


def test_low_resolution_layer_is_only_for_the_long_bridge():
    orb = tornado(300, 400)
    frame = np.zeros((H, W, 3), np.uint8)
    step(orb, [hand(1, 300, 400)])
    orb.crystals.draw(frame)
    assert not orb.crystals._coarse
    step(orb, [hand(1, 300, 400), hand(2, 1000, 400)])
    orb.crystals.draw(frame)
    assert orb.crystals._coarse
    orb.crystals.end_tornado()
    orb.crystals.draw(frame)
    assert not orb.crystals._coarse


@pytest.mark.perf
@pytest.mark.skipif(os.environ.get("SKIP_PERF") == "1", reason="SKIP_PERF=1")
def test_bridge_draw_p95_under_budget():
    orb = tornado(240, 420)
    hands = [hand(1, 240, 420), hand(2, 1060, 420)]
    step(orb, hands)
    frame = np.zeros((H, W, 3), np.uint8)
    times = []
    for i in range(130):
        step(orb, hands, 1)
        frame[:] = 0
        start = time.perf_counter()
        orb.crystals.draw(frame, audio=AudioState(0.8, 0.6, 0.4, 0.3, i % 14 == 0, i, True))
        if i >= 10:
            times.append((time.perf_counter() - start) * 1000)
    assert np.percentile(times, 95) < float(os.environ.get("BRIDGE_DRAW_P95_MS", 2.6))
