"""Kristal kelebekler ve parmak şıklatma (ORB_PASS): kamerasız testler."""
import glob
import os
import threading
import time

import numpy as np
import pytest

import config
import hud
import main
from audio import AudioState
from conftest import ROOT
from detector import (ControlState, Gesture, GestureStateMachine, HandTrackBook, LatestFrameWorker,
                      analyze_hand, combine, keep_snaps)
from effects import CrystalButterflyFlock, CrystalSwarm, LightOrbSystem, OrbState, PlasmaArcSystem
from recorder import replay
from test_shortcut_bar import Windows, run_main

W, H = config.FRAME_WIDTH, config.FRAME_HEIGHT
S = config.UI_SCALE
FRAME = (W, H)
DT = 1 / 30

# Sağ elin avucu kameraya dönükken landmark'ları: bilek (0, 0), el boyu 100, y aşağı.
OPEN = np.array([
    (0, 0), (-30, -20), (-55, -45), (-75, -65), (-98, -80),
    (-30, -95), (-36, -138), (-38, -162), (-40, -186), (0, -100), (0, -146), (0, -172), (0, -198),
    (25, -94), (29, -136), (31, -160), (33, -182), (48, -82), (56, -114), (60, -134), (63, -152)], np.float32)


def shaped(**points):
    result = OPEN.copy()
    for name, value in points.items():
        result[int(name[1:])] = value
    return result


CURLED = dict(p14=(25, -110), p15=(24, -90), p16=(22, -66), p18=(45, -95), p19=(43, -76), p20=(40, -56))
SPLAYED = shaped(p3=(-84, -62), p4=(-124, -78), p8=(-66, -178), p16=(54, -176), p20=(104, -132))
CONTACT = shaped(p3=(-50, -104), p4=(-35, -135), p7=(-52, -160), p8=(-60, -182),
                 p10=(5, -135), p11=(-6, -150), p12=(-20, -158), **CURLED)
RELEASED = shaped(p3=(-62, -90), p4=(-74, -118), p7=(-50, -160), p8=(-56, -180),
                  p10=(5, -118), p11=(10, -86), p12=(10, -58), **CURLED)
FIST = shaped(p3=(-40, -70), p4=(-14, -78), p6=(-30, -118), p7=(-28, -92), p8=(-22, -70),
              p10=(0, -120), p11=(2, -92), p12=(4, -66), **CURLED)
OK = shaped(p3=(-58, -90), p4=(-60, -118), p6=(-46, -132), p7=(-60, -138), p8=(-62, -126))
POINTING = shaped(p3=(-28, -84), p4=(-8, -92), p10=(0, -118), p11=(3, -88), p12=(4, -62), **CURLED)
GUN = shaped(p10=(0, -118), p11=(3, -88), p12=(4, -62), **CURLED)  # başparmak açılır, orta parmak yerinde
VICTORY = shaped(p3=(-20, -70), p4=(0, -72), **CURLED)


def hand(shape, x, y, hand_id=1, side="Right"):
    points = shape * (1.0 if side == "Right" else -1.0, 1.0) * S + (x, y)
    result = analyze_hand(points.astype(np.float32), side)
    result.hand_id = hand_id
    return result


def butterfly_hands(x=640, y=420, gap=16):
    """Avuçları kameraya dönük, başparmak uçları (x, y) çevresinde buluşan iki el."""
    reach = (98 + gap / 2) * S
    return [hand(OPEN, x - reach, y + 80 * S, 1, "Left"), hand(OPEN, x + reach, y + 80 * S, 2)]


def run(orb, hands, seconds, control=None):
    for _ in range(round(seconds / DT)):
        orb.update(DT, control or ControlState(orb_mode=True), hands, FRAME)
    return orb


def flock_orb(seconds=3.0):
    orb = LightOrbSystem()
    orb.enabled = True
    return run(orb, butterfly_hands(), seconds)


def snap(orb, *others, at=(900, 400), shape=RELEASED):
    snapper = hand(shape, *at, 7)
    snapper.snapped = True
    orb.update(DT, ControlState(orb_mode=True), [snapper, *others], FRAME)
    return orb


def test_synthetic_shapes_are_the_intended_poses():
    assert {name: hand(shape, 600, 500).pose for name, shape in (
        ("open", SPLAYED), ("fist", FIST), ("ok", OK), ("point", POINTING), ("victory", VICTORY))} == {
        "open": Gesture.OPEN, "fist": Gesture.FIST, "ok": Gesture.OK_SIGN, "point": Gesture.DIMMER,
        "victory": Gesture.VICTORY}
    assert hand(SPLAYED, 600, 500).is_five_splayed
    assert hand(CONTACT, 600, 500).thumb_middle_ratio < config.SNAP_CONTACT_MAX


# --- 1) Kelebek pozu: LIGHTING'de yalnızca spot, ORB PASS'te kelebekler -----------------------------

def test_two_open_palms_stay_a_spot_light_in_lighting(clock):
    hands = butterfly_hands()
    assert combine(hands) is Gesture.OPEN_PAIR
    machine = GestureStateMachine(clock=clock)
    machine.state.locked = False
    for _ in range(30):
        clock.advance(DT)
        state = machine.update(hands, FRAME)
    assert state.gesture is Gesture.OPEN_PAIR and state.spot_active
    assert not hasattr(state, "butterfly") and not hasattr(Gesture, "BUTTERFLY")
    orb = run(LightOrbSystem(), hands, 1.0, state)  # mod kapalı
    assert orb.state is OrbState.OFF and orb.butterflies.count == 0


@pytest.mark.parametrize("start", [OrbState.OFF, OrbState.HELD, OrbState.FLYING])
def test_pose_starts_butterflies(start):
    orb = LightOrbSystem()
    orb.enabled = True
    orb.state, orb.pos, orb.holder = start, (640.0, 420.0), 1 if start is OrbState.HELD else None
    orb.portal = start is OrbState.HELD
    run(orb, butterfly_hands(), 0.5)
    assert orb.state is OrbState.BUTTERFLIES and orb.status == "ORB PASS: BUTTERFLIES"
    assert orb.holder is None and not orb.portal
    assert 1 <= orb.butterflies.count < config.ORB_BUTTERFLY_MAX_COUNT
    run(orb, butterfly_hands(), 4.0)
    assert orb.butterflies.count == config.ORB_BUTTERFLY_MAX_COUNT


def test_brief_or_distant_pose_does_not_start():
    orb = LightOrbSystem()
    orb.enabled = True
    run(orb, butterfly_hands(), 0.1)
    assert orb.butterflies.count == 0
    run(orb, [], 0.1)
    run(orb, butterfly_hands(gap=160), 1.0)
    assert not orb.is_butterflies
    backs = [hand(OPEN, 640 - 106 * S, 500, 1, "Left"), hand(OPEN, 640 + 106 * S, 500, 2)]
    for h, side in zip(backs, ("Right", "Left")):
        h.handedness = side  # elin sırtı dönük
    run(orb, backs, 1.0)
    assert not orb.is_butterflies


def test_pose_is_ignored_while_crystals_are_active():
    orb = LightOrbSystem()
    orb.enabled, orb.state = True, OrbState.SWARM
    orb.crystals.burst((640.0, 360.0))
    run(orb, butterfly_hands(), 0.3)
    assert orb.is_crystal and orb.butterflies.count == 0


def test_clear_removes_butterflies_until_the_pose_is_released():
    orb = flock_orb()
    orb.clear()
    assert orb.state is OrbState.OFF and orb.butterflies.count == 0
    run(orb, butterfly_hands(), 1.0)
    assert orb.state is OrbState.OFF
    run(orb, [], 0.1)
    run(orb, butterfly_hands(), 0.5)
    assert orb.is_butterflies
    orb.set_enabled(False)
    assert orb.state is OrbState.OFF and orb.butterflies.count == 0


def test_other_particle_themes_use_the_pose_without_changing_the_orb():
    orb = LightOrbSystem()
    orb.enabled = True
    orb.particles.set_theme("SNOW")
    run(orb, butterfly_hands(), 1.0)
    assert orb.particles.count > 3 and orb.butterflies.count == 0
    assert orb.state is OrbState.OFF  # pozun açık elleri top da doğurmaz
    frame = np.zeros((H, W, 3), np.uint8)
    orb.draw(frame)
    assert frame.any()
    orb.clear()
    assert orb.particles.count == 0


# --- 2) Kalıcı dolaşma ve görünüm --------------------------------------------------------------------

def test_butterflies_never_vanish_and_stay_inside():
    orb = flock_orb(4.0)
    flock = orb.butterflies
    size, seen, turns = flock.size[:, None], [], []
    before = flock.vel.copy()
    for _ in range(round(15 / DT)):
        orb.update(DT, ControlState(), [], FRAME)
        assert flock.count == config.ORB_BUTTERFLY_MAX_COUNT
        assert (flock.pos >= size).all() and (flock.pos <= np.array(FRAME) - size).all()
        dot = (before * flock.vel).sum(1) / np.hypot(*before.T) / np.hypot(*flock.vel.T)
        turns.append(np.arccos(np.clip(dot, -1, 1)).max())
        before = flock.vel.copy()
        seen.append(flock.pos.copy())
    assert orb.is_butterflies
    assert max(turns) < 0.6  # kavisle döner: hiçbir adımda sert sekme yok
    seen = np.array(seen)
    assert (np.hypot(*np.ptp(seen, axis=0).T) > 200 * S).all()  # her biri gerçekten dolaşır
    assert np.hypot(*np.diff(seen, axis=0).T).max() <= config.ORB_BUTTERFLY_MAX_SPEED * DT * 1.01
    frame = np.zeros((H, W, 3), np.uint8)
    orb.draw(frame)
    for x, y in flock.pos.astype(int):  # hepsi hâlâ tam parlaklıkta çiziliyor
        assert frame[max(y - 12, 0):y + 12, max(x - 12, 0):x + 12].max() > 200


def drawn(flock, frame=None, **kwargs):
    frame = np.zeros((H, W, 3), np.uint8) if frame is None else frame
    flock.draw(frame, CrystalSwarm().palette, **kwargs)
    return frame


def single(x=640, y=360, flap=0.0):
    flock = CrystalButterflyFlock()
    flock.begin(((x, y), ()), FRAME)
    flock.age[0], flock._flap[0], flock.pos[0] = 1.0, flap, (x, y)
    return flock


def test_wings_flap_and_leave_a_notch_between_the_tails():
    def silhouette(flap):
        flock = single(flap=flap)
        white = drawn(flock, np.full((H, W, 3), 255, np.uint8))
        glass = np.abs(flock._shape(flock.size[:1], np.array([0.28 + 0.72 * abs(np.cos(flap))]))[0, :26])
        assert (white < 255).any()  # parlak zeminde de seçilir
        return glass[:, 0].max(), drawn(flock).max(axis=2) > 90, flock.size[0]

    span, wide, size = silhouette(0.0)
    narrow_span, narrow, _ = silhouette(np.pi / 2)
    assert narrow_span == pytest.approx(0.28 * span)
    assert narrow.any(axis=0).sum() < 0.6 * wide.any(axis=0).sum()
    assert wide.sum() > 0.4 * size ** 2
    tails = wide[int(360 + 0.95 * size)]  # kuyrukların ortasında çentik
    assert tails.any() and not tails[640 - 4:640 + 5].any()


def test_draw_touches_only_the_butterflies_and_fades_in():
    flock = single()
    before = np.full((H, W, 3), 120, np.uint8)
    frame = drawn(flock, before.copy())
    rows, columns = np.nonzero((frame != before).any(axis=2))
    assert np.ptp(rows) < 200 * S and np.ptp(columns) < 200 * S
    full = int(drawn(flock).sum())
    flock.age[0] = 0.08
    assert 0 < int(drawn(flock).sum()) < 0.5 * full


@pytest.mark.parametrize("corner", [(0, 0), (W, H), (0, H)])
def test_drawing_at_the_frame_edge(corner):
    flock = CrystalButterflyFlock()
    flock.begin((corner, ()), FRAME)
    for _ in range(60):
        flock.update(DT, (corner, ()), FRAME)
        drawn(flock)
    assert flock.count > 5


def test_overlapping_butterflies_do_not_disturb_each_other():
    pair = CrystalButterflyFlock()
    for x in (600, 640):
        pair._spawn(((x, 360), ()), FRAME)
    pair.age[:2] = 1.0
    both, alone = drawn(pair), np.zeros((H, W, 3), np.uint8)
    pair.count = 1
    drawn(pair, alone)
    untouched = np.s_[:, :int(640 - 2.0 * pair.size[1])]  # ikincinin uzanamadığı yer
    assert alone[untouched].any()
    assert np.abs(both[untouched].astype(int) - alone[untouched]).max() <= 2


def test_theme_music_and_light():
    orb = flock_orb()
    theme = orb.crystals.theme_index
    x, y, color, strength, spread, _ = orb.light_source
    assert 0 < x < W and 0 < y < H and strength > 0.25 and 0 < spread <= 1
    orb.cycle_color()
    assert orb.crystals.theme_index == (theme + 1) % len(config.CRYSTAL_THEMES)
    run(orb, [], 1.0)
    assert np.abs(np.subtract(orb.light_source[2], color)).max() > 20  # renk yeni temaya geçti
    for beat_id in (1, 2):
        orb.set_audio(AudioState(bass=0.8, beat_id=beat_id, available=True), DT)
    assert orb.crystals.theme_index == (theme + 2) % len(config.CRYSTAL_THEMES)
    flock = orb.butterflies
    loud = AudioState(level=0.8, bass=0.0, mid=0.8, treble=0.9, available=True)
    assert drawn(flock, audio=loud, lively=True).sum() > drawn(flock).sum()


# --- 3) Parmak şıklatma ------------------------------------------------------------------------------

def track(book, shapes, start=0.0, dt=DT):
    """Aynı eli art arda pozlarla takip defterinden geçirir; her karenin HandState'i."""
    result = []
    for k, shape in enumerate(shapes):
        raw = analyze_hand((shape * S + (640, 500)).astype(np.float32), "Right")
        result += book.update([raw], start + k * dt)
    return result


def blend(a, b, frames):
    return [a + (b - a) * t for t in np.linspace(0.0, 1.0, frames)]


SNAP = [CONTACT] * 4 + [CONTACT * 0.5 + RELEASED * 0.5] + [RELEASED] * 6


@pytest.mark.parametrize("dt", [1 / 30, 1 / 15])
def test_snap_is_detected_once(dt):
    seen = track(HandTrackBook(), SNAP, dt=dt)
    assert [h.snapped for h in seen].count(True) == 1
    first = next(i for i, h in enumerate(seen) if h.snapped)
    assert first <= 6  # darbeyle birlikte, gecikmeden
    assert seen[3].snap_armed and not seen[-1].snap_armed
    assert seen[first].thumb_middle_ratio > config.SNAP_CONTACT_MAX  # filtrelenmemiş ölçü


@pytest.mark.parametrize("shapes", [
    [OPEN] * 20, [FIST] * 20, [OK] * 20, [CONTACT] * 20, [POINTING] * 20,
    blend(OPEN, FIST, 6) + [FIST] * 5 + blend(FIST, OPEN, 6), blend(FIST, OPEN, 3),
    [OK] * 5 + blend(OK, OPEN, 4) + [OPEN] * 5, [CONTACT] * 5 + blend(CONTACT, OPEN, 4) + [OPEN] * 5,
    [POINTING] * 6 + [GUN] * 6,  # yalnızca başparmak açılır
    [OPEN] * 5 + [CONTACT] + [RELEASED] * 5,  # tek karelik yan yana geçiş
    [CONTACT] * 5 + blend(CONTACT, RELEASED, 45) + [RELEASED] * 5,  # yavaş açılma (1,5 sn)
], ids=["open", "fist", "ok", "contact", "point", "open-fist-open", "fist-open", "ok-open", "contact-open",
        "point-gun", "passing", "slow"])
def test_other_movements_are_not_a_snap(shapes):
    assert not any(h.snapped for h in track(HandTrackBook(), shapes))


@pytest.mark.parametrize("path", glob.glob(os.path.join(ROOT, "recordings", "*.json")), ids=os.path.basename)
def test_real_recordings_without_a_snap_stay_quiet(path):
    assert not any(h.snapped for _, hands in replay(path) for h in hands)


def test_cooldown_between_snaps():
    book = HandTrackBook()
    count = lambda start: sum(h.snapped for h in track(book, SNAP, start))
    assert count(0.0) == 1
    assert count(0.37) == 0  # bekleme süresi içinde; sonradan da tetiklenmez
    assert count(1.2) == 1


def test_unread_snap_survives_a_newer_result():
    def result(snapped):
        h = hand(OPEN, 600, 400, 3)
        h.snapped = snapped
        return [h]

    done = threading.Semaphore(0)

    def process(frame):
        done.release()
        return result(frame == "snap")

    worker = LatestFrameWorker(process, keep_snaps)
    try:
        for frame in ("snap", "next"):
            worker.submit(frame)
            assert done.acquire(timeout=5)
            deadline = time.monotonic() + 5
            while worker._result is None and time.monotonic() < deadline:
                time.sleep(0.001)
        time.sleep(0.05)
        assert worker.poll()[0].snapped
        worker.submit("later")
        assert done.acquire(timeout=5)
        time.sleep(0.05)
        assert not worker.poll()[0].snapped
    finally:
        worker.close()


# --- 4) Şıklatmayla kristallere dönüşme ve mevcut zincir -----------------------------------------------

def test_snap_shatters_each_butterfly_where_it_is():
    orb = flock_orb(6.0)
    flock, crystals = orb.butterflies, orb.crystals
    origins = flock.pos[:flock.count].copy()
    snap(orb)
    assert orb.state is OrbState.SWARM and flock.count == 0
    assert crystals.active and not crystals.tornado and not crystals.gathering
    assert orb.holder is None and orb.vel == (0.0, 0.0)
    assert orb._ring[:2] == pytest.approx(hand(RELEASED, 900, 400).center)
    for part in (crystals.pos, crystals.d_pos, crystals.f_pos):
        gaps = np.hypot(*(part[:, None] - origins[None]).transpose(2, 0, 1))
        assert gaps.min(axis=1).max() < 7 * S
    owners = np.bincount(np.hypot(*(crystals.pos[:, None] - origins[None]).transpose(2, 0, 1)).argmin(axis=1),
                         minlength=len(origins))
    assert owners.min() >= 2 and np.ptp(owners) <= 2  # dengeli dağılım
    previous = crystals.f_pos.copy()
    for _ in range(30):  # uzaktaki ön plan parçaları sürünün ortasına ışınlanmaz
        run(orb, [], DT)
        assert np.hypot(*(crystals.f_pos - previous).T).max() < 1900 * S * DT
        previous = crystals.f_pos.copy()


def test_shards_keep_part_of_the_flight_velocity():
    still, moving = CrystalSwarm(), CrystalSwarm()
    still.shatter_from([(400, 300)])
    moving.shatter_from([(400, 300)], [(200, 0)])
    for a, b in ((still.vel, moving.vel), (still.d_vel, moving.d_vel), (still.f_vel, moving.f_vel)):
        np.testing.assert_allclose(b - a, np.tile((200 * config.CRYSTAL_SHATTER_CARRY, 0), (len(a), 1)), atol=1e-2)


@pytest.mark.parametrize("two_hands", [False, True])
def test_swarm_chain_works_after_a_snap(two_hands):
    orb = snap(flock_orb())
    hands = [hand(SPLAYED, 400, 560, 1)] + ([hand(SPLAYED, 950, 560, 2)] if two_hands else [])
    run(orb, hands, 2.0)
    assert orb.state is OrbState.TORNADO
    assert (orb.crystals._bridge > 0.9) == two_hands
    run(orb, [hand(VICTORY, 400, 560, 1)], 0.5)
    assert orb.state is OrbState.SWARM and not orb.crystals.tornado
    theme = orb.crystals.theme_index
    orb.cycle_color()
    assert orb.crystals.theme_index != theme
    run(orb, [hand(FIST, 400, 560, 1)], 1.0)
    assert orb.state is OrbState.HELD and orb.holder == 1 and not orb.crystals.active
    frame = np.zeros((H, W, 3), np.uint8)
    orb.draw(frame)
    assert frame.any()


def test_hand_closing_after_the_snap_does_not_gather_at_once():
    orb = snap(flock_orb())
    fist = [hand(FIST, 900, 400, 7)]
    run(orb, fist, config.ORB_BUTTERFLY_FIST_GRACE)
    assert orb.state is OrbState.SWARM and not orb.crystals.gathering
    run(orb, fist, 0.9)  # bilerek tutulan yumruk toplar
    assert orb.state is OrbState.HELD


def test_snap_without_butterflies_does_nothing():
    for state in (OrbState.OFF, OrbState.FLYING):
        orb = LightOrbSystem()
        orb.enabled, orb.state, orb.pos = True, state, (200.0, 200.0)
        assert snap(orb).state is state


# --- HUD, yardım ve tuşlar ---------------------------------------------------------------------------

def test_hud_title_help_and_debug_are_ascii(monkeypatch):
    texts = []
    monkeypatch.setattr(hud, "put_text", lambda frame, text, *rest: texts.append(text))
    hud.draw_hud(np.zeros((H, W, 3), np.uint8), 30.0,
                 ControlState(orb_mode=True, orb_status="ORB PASS: BUTTERFLIES"))
    assert any(text.startswith("ACTIVE | ORB PASS (BUTTERFLIES)") for text in texts)
    assert hud.ORB_HINT in texts  # 720p'de kırpılmadı
    lighting, orb = (" ".join(hud.help_lines(mode)[1]) for mode in (False, True))
    assert "utterfl" not in lighting
    assert "BUTTERFLIES" in orb and "SNAP" in orb
    armed = track(HandTrackBook(), [CONTACT] * 3)[-1]
    debug = [text for text, _ in hud._debug_lines(armed)]
    assert any(text.startswith("snap tm=0.") and "armed=Y" in text for text in debug)
    assert "".join(texts + debug + [lighting, orb]).isascii()


def test_butterflies_reach_the_virtual_camera(monkeypatch):
    orb = flock_orb()
    monkeypatch.setattr(main, "LightOrbSystem", lambda: orb)
    sent, _, _ = run_main(monkeypatch, [255, 255], ["--orb", "--virtual-cam"], Windows())
    empty = LightOrbSystem()
    monkeypatch.setattr(main, "LightOrbSystem", lambda: empty)
    plain, _, _ = run_main(monkeypatch, [255, 255], ["--orb", "--virtual-cam"], Windows())
    assert (sent[-1] != plain[-1]).any(axis=2).sum() > 5000


def test_scene_draws_plasma_and_butterflies_together():
    from lighting import VirtualLightingEngine
    frame = np.full((H, W, 3), 60, np.uint8)
    output = main.render_scene(VirtualLightingEngine(), flock_orb(), frame, ControlState(orb_mode=True), [], DT,
                               plasma=PlasmaArcSystem())
    assert output.shape == frame.shape and output.dtype == np.uint8 and output.max() > 200


@pytest.mark.perf
@pytest.mark.skipif(os.environ.get("SKIP_PERF") == "1", reason="SKIP_PERF=1")
def test_full_flock_draw_p95_under_budget():
    flock, palette = flock_orb(4.0).butterflies, CrystalSwarm().palette
    assert flock.count == config.ORB_BUTTERFLY_MAX_COUNT
    frame, times = np.zeros((H, W, 3), np.uint8), []
    for i in range(260):
        flock.update(DT, None, FRAME)
        frame[:] = 40
        start = time.perf_counter()
        flock.draw(frame, palette, audio=AudioState(0.8, 0.6, 0.4, 0.3, i % 14 == 0, i, True))
        if i >= 20:
            times.append((time.perf_counter() - start) * 1000)
    p95 = float(np.percentile(times, 95))
    print(f"p95 = {p95:.2f} ms, medyan = {np.median(times):.2f} ms")
    assert p95 < float(os.environ.get("BUTTERFLY_DRAW_P95_MS", 2.6))
