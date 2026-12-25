"""Beş düzeltmenin testleri: effects (ses-fizik, beat_id, bokeh, ROI), lighting (_apply_orb),
detector (fener/çubuk, hover toleransı), audio (rms sıfırlama), main (HUD taşması, metinler)."""
import os
import time

import numpy as np
import pytest

import audio as audio_module
import config
import main
from audio import AudioReactiveAnalyzer, AudioState
from detector import ControlState, Gesture, GestureStateMachine, HandState
from effects import CrystalSwarm, LightOrbSystem, OrbState
from lighting import VirtualLightingEngine

FRAME = (config.FRAME_WIDTH, config.FRAME_HEIGHT)
DT = 1 / 30
SKIP_PERF = os.environ.get("SKIP_PERF") == "1"


# ---------------------------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------------------------

def sound(beat_id=0, bass=0.6, beat=True):
    return AudioState(level=0.5, bass=bass, mid=0.3, treble=0.2, beat=beat, beat_id=beat_id,
                      available=True)


def crystal_orb(tornado=False):
    """SWARM (veya TORNADO) durumunda, kristal update çağrılarını kaydeden bir LightOrbSystem."""
    orb = LightOrbSystem()
    orb.enabled = True
    orb.state = OrbState.SWARM
    orb.crystals.burst((640.0, 360.0))
    if tornado:
        orb.crystals._launch = 0.0
        orb.crystals.begin_tornado((640.0, 500.0))
        orb.state = OrbState.TORNADO
    calls = []
    real_update = orb.crystals.update

    def spy(dt, target, hand_vel, frame_size, bass=0.0, new_beat=False, *args, **kwargs):
        calls.append((bass, new_beat))
        return real_update(dt, target, hand_vel, frame_size, bass, new_beat, *args, **kwargs)

    orb.crystals.update = spy
    return orb, calls


def step(orb, audio=None, set_audio=True):
    """main.py'deki sıra: set_audio -> update (draw çağrılmaz: headless)."""
    if set_audio:
        orb.set_audio(audio, DT)
    orb.update(DT, ControlState(), [], FRAME)


def steered_swarm(frames=150):
    swarm = CrystalSwarm()
    swarm.burst((640.0, 360.0))
    for _ in range(frames):
        swarm.update(DT, (640.0, 360.0), (0.0, 0.0), FRAME)
    return swarm


def make_hand(fingers, points):
    return HandState(
        finger_count=sum(fingers), fingers=tuple(fingers), pinch_ratio=1.0,
        points=np.asarray(points, np.float32), reference=100.0, is_pinching=False,
        finger_gap=0.5, is_fingers_together=False, is_fingers_spread=False,
    )


def hand_at(x, y, fingers=(False, False, False, False, False)):
    """Tüm noktaları (x, y) çevresinde olan el; işaret ucu (8) tam (x, y)'de."""
    points = np.tile(np.array([x, y], np.float32), (21, 1))
    points += np.linspace(-20, 20, 21, dtype=np.float32)[:, None]
    points[8] = (x, y)
    return make_hand(fingers, points)


# ---------------------------------------------------------------------------------------------
# 1) effects/orb.py, effects/crystals.py: ses aynı karede fiziğe, beat_id tekil vuruş, M kapanınca nötr
# ---------------------------------------------------------------------------------------------

def test_set_audio_reaches_swarm_physics_without_draw():
    orb, calls = crystal_orb()
    step(orb, sound(beat_id=4))  # ilk durum: referans beat_id, vuruş yok
    step(orb, sound(beat_id=5, bass=0.8))  # yeni vuruş: aynı karede fiziğe ulaşır
    assert calls[-2] == (pytest.approx(0.6), False)
    assert calls[-1] == (pytest.approx(0.8), True)


def test_same_beat_id_does_not_retrigger():
    orb, calls = crystal_orb()
    step(orb, sound(beat_id=1))
    step(orb, sound(beat_id=2))
    step(orb, sound(beat_id=2))  # audio.beat hâlâ True ama beat_id aynı
    step(orb, set_audio=False)  # set_audio olmadan ikinci update
    assert [beat for _, beat in calls] == [False, True, False, False]


def test_audio_off_returns_physics_to_neutral_same_frame():
    orb, calls = crystal_orb()
    step(orb, sound(beat_id=1, bass=0.9))
    step(orb, None)  # M kapandı
    assert calls[-1] == (0.0, False)
    step(orb, AudioState())  # available=False da nötr
    assert calls[-1] == (0.0, False)


def test_tornado_reacts_to_new_beat_once():
    orb, calls = crystal_orb(tornado=True)
    step(orb, sound(beat_id=7))
    assert orb.crystals._t_kick == 0.0
    step(orb, sound(beat_id=8))
    assert calls[-1][1] is True
    assert orb.crystals._t_kick == pytest.approx(1.0, abs=0.3)
    kick = orb.crystals._t_kick
    step(orb, sound(beat_id=8))
    assert orb.crystals._t_kick < kick  # yeniden tetiklenmedi, sönümleniyor


def test_swarm_to_tornado_does_not_double_trigger():
    orb, calls = crystal_orb()
    step(orb, sound(beat_id=1))
    step(orb, sound(beat_id=2))  # vuruş sürüde tüketildi
    orb.crystals._launch = 0.0
    orb.crystals.begin_tornado((640.0, 500.0))
    orb.state = OrbState.TORNADO
    step(orb, sound(beat_id=2))  # aynı vuruş, audio.beat hâlâ True
    assert calls[-1][1] is False
    assert orb.crystals._t_kick == 0.0


def test_new_beat_after_clear_is_not_missed():
    orb, calls = crystal_orb()
    step(orb, sound(beat_id=1))
    orb.crystals.clear()
    orb.crystals.burst((640.0, 360.0))
    step(orb, sound(beat_id=2))
    assert calls[-1][1] is True


def test_swarm_beat_pushes_crystals_outward():
    a, b = steered_swarm(30), steered_swarm(30)
    out = a.pos - a.pos.mean(axis=0)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-3
    a.update(DT, (640.0, 360.0), (0.0, 0.0), FRAME, bass=0.5, new_beat=True)
    b.update(DT, (640.0, 360.0), (0.0, 0.0), FRAME, bass=0.5, new_beat=False)
    radial = ((a.vel - b.vel) * out).sum(axis=1)  # vuruşun eklediği hızın dışa bileşeni
    assert radial.mean() > 50.0 * config.UI_SCALE


def test_dead_code_removed():
    swarm = CrystalSwarm()
    assert not hasattr(swarm, "trail")
    assert not hasattr(swarm, "_prev_beat")
    assert not hasattr(swarm, "_t_beat")
    from effects import ButterflyParticleSystem
    assert not hasattr(ButterflyParticleSystem, "_fade")


# ---------------------------------------------------------------------------------------------
# 1) effects/crystals.py: ön plan ROI, bokeh görünürlüğü, çizim süresi
# ---------------------------------------------------------------------------------------------

def drawn_bbox(frame):
    ys, xs = np.nonzero(frame.max(axis=2))
    return xs.min(), ys.min(), xs.max(), ys.max()


def test_foreground_shards_stay_in_parallax_envelope():
    swarm = steered_swarm(300)
    center = swarm.pos.mean(axis=0)
    limit = config.CRYSTAL_FG_TETHER * config.UI_SCALE * 1.25 + 1.0
    dist = np.linalg.norm(swarm.f_pos - center, axis=1)
    assert dist.max() <= limit + 60 * config.UI_SCALE  # merkez hafif gecikmeli izlenir


def test_free_swarm_roi_is_compact():
    swarm = steered_swarm(300)
    frame = np.zeros((FRAME[1], FRAME[0], 3), np.uint8)
    swarm.draw(frame)
    x1, y1, x2, y2 = drawn_bbox(frame)
    area = (x2 - x1) * (y2 - y1)
    assert area < 0.4 * FRAME[0] * FRAME[1]


def test_bokeh_dust_is_visible_without_white_blowout():
    swarm = steered_swarm()
    with_dust = np.zeros((FRAME[1], FRAME[0], 3), np.uint8)
    swarm.draw(with_dust)
    saved = swarm.d_pos.copy()
    swarm.d_pos[:] = (-5000.0, -5000.0)
    without = np.zeros_like(with_dust)
    swarm.draw(without)
    swarm.d_pos[:] = saved
    diff = np.clip(with_dust.astype(int) - without.astype(int), 0, None).max(axis=2)
    peaks = np.array([diff[max(int(y) - 3, 0):int(y) + 4, max(int(x) - 3, 0):int(x) + 4].max()
                      for x, y in swarm.d_pos])
    assert np.median(peaks) >= 80  # tozlar seçilir
    assert (peaks >= 60).mean() >= 0.9
    assert (with_dust.min(axis=2) >= 250).sum() == 0  # beyaz patlama yok


def test_dust_cores_fade_near_swarm_center():
    swarm = CrystalSwarm()
    swarm.burst((640.0, 360.0))  # tüm tozlar merkezde
    frame = np.zeros((FRAME[1], FRAME[0], 3), np.uint8)
    swarm.draw(frame)
    assert (frame.min(axis=2) >= 250).sum() == 0


@pytest.mark.perf
@pytest.mark.skipif(SKIP_PERF, reason="SKIP_PERF=1")
def test_free_swarm_draw_p95_under_budget():
    swarm = steered_swarm()
    frame = np.zeros((FRAME[1], FRAME[0], 3), np.uint8)
    times = []
    for i in range(80):
        swarm.update(DT, (640.0, 360.0), (0.0, 0.0), FRAME)
        frame[:] = 0
        start = time.perf_counter()
        swarm.draw(frame)
        if i >= 10:
            times.append((time.perf_counter() - start) * 1000)
    assert np.percentile(times, 95) < float(os.environ.get("CRYSTAL_DRAW_P95_MS", 2.5))


# ---------------------------------------------------------------------------------------------
# 2) lighting.py: _apply_orb yalnızca kullanılan kernel'i ölçekler
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("portal,expected", [(0.0, 1), (1.0, 1), (0.5, 2)])
def test_apply_orb_scales_only_used_kernel(monkeypatch, portal, expected):
    engine = VirtualLightingEngine()
    calls = []
    real = VirtualLightingEngine._scaled_kernel

    def counting(kernel, scale):
        calls.append(kernel.shape)
        return real(kernel, scale)

    monkeypatch.setattr(VirtualLightingEngine, "_scaled_kernel", staticmethod(counting))
    output = np.full((FRAME[1], FRAME[0], 3), 80, np.uint8)
    engine._apply_orb(output, (640.0, 360.0, (255.0, 200.0, 120.0), 1.0, portal, 0.0), mult=1.3)
    assert len(calls) == expected
    assert output.max() > 80  # ışık yine uygulandı


def test_apply_orb_without_audio_does_not_scale(monkeypatch):
    engine = VirtualLightingEngine()
    calls = []
    monkeypatch.setattr(VirtualLightingEngine, "_scaled_kernel",
                        staticmethod(lambda kernel, scale: calls.append(1) or kernel))
    output = np.full((FRAME[1], FRAME[0], 3), 80, np.uint8)
    engine._apply_orb(output, (640.0, 360.0, (255.0, 200.0, 120.0), 1.0, 1.0, 0.0), mult=1.0)
    assert calls == []


# ---------------------------------------------------------------------------------------------
# 3) detector.py: fener çubuğu temizler, hover toleransı kare genişliğine göre
# ---------------------------------------------------------------------------------------------

def test_lantern_start_clears_toolbar(clock):
    machine = GestureStateMachine(clock=clock)
    state = machine.state
    state.toolbar_rects = ((10, 10, 50, 50), (60, 10, 100, 50))
    state.toolbar_hover = 1
    state.toolbar_progress = 0.5
    fist = hand_at(400.0, 300.0)
    assert fist.pose is Gesture.FIST
    clock.now = 10.0
    machine._fist_since = clock.now - config.LANTERN_FIST_HOLD_SECONDS - 0.01
    assert machine._update_lantern([fist], clock.now) is True
    assert state.lantern
    assert state.toolbar_rects == ()
    assert state.toolbar_hover is None
    assert state.toolbar_progress == 0.0


@pytest.mark.parametrize("frame_size,moved", [((640, 360), True), ((1280, 720), False)])
def test_hover_tolerance_scales_with_frame_width(clock, frame_size, moved):
    machine = GestureStateMachine(clock=clock)
    machine.state.regions = [config.RegionState(id=1, bbox=(100, 100, 300, 300), mode=config.MODES[0])]
    machine._candidate = Gesture.DIMMER
    pointer = (False, True, False, False, False)
    shift = 25.0  # 640 genişlikte tolerans 19.2 px, 1280'de 38.4 px
    assert config.ROI_STILL_TOLERANCE * 640 < shift < config.ROI_STILL_TOLERANCE * 1280

    clock.now = 1.0
    assert machine._update_hover([hand_at(200.0, 200.0, pointer)], clock.now, frame_size)
    clock.now = 1.3
    machine._update_hover([hand_at(200.0 + shift, 200.0, pointer)], clock.now, frame_size)
    progress = machine.state.hover_progress
    if moved:
        assert progress == pytest.approx(0.0)  # yeni çapa: sayaç baştan
    else:
        assert progress == pytest.approx(0.3 / config.REGION_SELECT_HOLD_SECONDS)


# ---------------------------------------------------------------------------------------------
# 4) audio.py: sessizlikte ve stop() sonrası rms sıfır
# ---------------------------------------------------------------------------------------------

def fed_analyzer():
    analyzer = AudioReactiveAnalyzer(noise_floor=0.0)
    t = np.arange(2048) / 44100.0
    analyzer.feed_samples(0.5 * np.sin(2 * np.pi * 80.0 * t), 44100)
    assert analyzer.rms > 0.1
    return analyzer


def test_rms_resets_after_stall(monkeypatch):
    analyzer = fed_analyzer()
    assert analyzer.get_state().available
    later = time.monotonic() + audio_module._STALL_SECONDS + 0.5
    monkeypatch.setattr(audio_module.time, "monotonic", lambda: later)
    assert analyzer.get_state() == audio_module._SILENT
    assert analyzer.rms == 0.0


def test_rms_resets_on_stop():
    analyzer = fed_analyzer()
    analyzer.stop()
    assert analyzer.rms == 0.0
    assert analyzer.get_state() == audio_module._SILENT


# ---------------------------------------------------------------------------------------------
# 5) main.py: HUD taşmaz, metinler tutarlı
# ---------------------------------------------------------------------------------------------

def busy_control():
    regions = [config.RegionState(id=i, bbox=(10 * i, 10, 10 * i + 50, 60), mode=config.MODES[0])
               for i in range(1, 4)]
    return ControlState(locked=False, orb_mode=True, orb_status="ORB PASS: TORNADO", regions=regions)


@pytest.mark.parametrize("size", [(1280, 720), (640, 360)])
def test_draw_hud_with_all_badges_does_not_overflow(size):
    width, height = size
    frame = np.full((height, width, 3), 200, np.uint8)
    main.draw_hud(frame, 30.0, busy_control(), vcam_on=True, audio_text="AUDIO SYS: BANDS")
    margin = main.px(16)
    # Kapsülün üst şeridi (yazıların üstü) sağdaki kenar boşluğuna taşmamalı.
    top_band = frame[margin:margin + main.px(8), width - margin:]
    assert (top_band == 200).all()
    assert (frame[margin + main.px(8), margin + main.px(20)] != 200).any()  # kapsül çizildi


def test_help_text_matches_portal_hold():
    _, gestures, _, _ = main.help_lines(True)
    portal = next(line for line in gestures if "PORTAL form" in line)
    assert f"{config.ORB_PORTAL_HOLD_SECONDS:.1f}s" in portal


def test_orb_hint_mentions_crystals_and_fits_720p():
    import cv2
    assert "crystal" in main.ORB_HINT.lower() and "tornado" in main.ORB_HINT.lower()
    assert main.ORB_HINT.isascii()
    width = cv2.getTextSize(main.ORB_HINT, main.FONT, 0.45 * config.UI_SCALE, main.px(1))[0][0]
    assert width + main.px(32) <= config.FRAME_WIDTH - 2 * main.px(16)
