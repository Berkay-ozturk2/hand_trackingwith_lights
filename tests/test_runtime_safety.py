"""Çalışma zamanı güvenliği: top ve çevre ışığı aynı karede, kayıt/ses eşzamanlılığı, HUD ve yardım
panelinin kareye sığması, düğme geri bildirimi, aynasız görüntüde avuç yönü. Kamera/mikrofon açmaz."""
import threading
import time

import numpy as np
import pytest

import config
import hud
import main
import recorder as recorder_module
import regionbar
from audio import _SILENT, AudioReactiveAnalyzer
from detector import ControlState, analyze_hand
from effects import LightOrbSystem, OrbState
from lighting import VirtualLightingEngine
from recorder import LandmarkRecorder, load_recording

W, H = config.FRAME_WIDTH, config.FRAME_HEIGHT
DT = 1 / 30


# --- main.py: top ve ışığı aynı karede -----------------------------------------------------------

def test_orb_light_and_orb_share_position_in_same_frame(monkeypatch):
    engine, orb = VirtualLightingEngine(), LightOrbSystem()
    orb.enabled = True
    orb.state = OrbState.FLYING
    orb.pos, orb.vel, orb.intensity = (300.0, 360.0), (2400.0, 0.0), 1.0
    lit, drawn = [], []
    real_apply, real_draw = engine.apply, orb.draw

    def apply(frame, control, person_mask, low_light, light, audio_mod):
        lit.append(tuple(light[:2]))
        return real_apply(frame, control, person_mask, low_light, light, audio_mod)

    def draw(frame, audio=None):
        drawn.append(tuple(orb.pos))
        real_draw(frame, audio)

    monkeypatch.setattr(engine, "apply", apply)
    monkeypatch.setattr(orb, "draw", draw)
    frame = np.full((H, W, 3), 60, np.uint8)
    for _ in range(4):
        output = main.render_scene(engine, orb, frame, ControlState(), [], DT)
    assert lit == drawn
    assert len(set(drawn)) == 4  # top gerçekten hareket etti
    assert output.shape == frame.shape and output.dtype == np.uint8
    assert (frame == 60).all()  # algılamaya verilen kare değişmedi


# --- recorder.py ---------------------------------------------------------------------------------

HAND = [("Right", np.ones((21, 2), np.float32))]


def test_frame_in_flight_is_dropped_when_recording_stops(tmp_path, monkeypatch):
    recorder = LandmarkRecorder(directory=str(tmp_path), seconds=60)
    written = []
    monkeypatch.setattr(recorder, "_write", lambda path, frames, size: written.append(frames))
    recorder.start(now=0.0)
    recorder.add(0.1, HAND, (W, H))
    real_round = np.round

    def round_then_stop(*args):  # add() sürerken ana döngü kaydı bitirir
        recorder.stop()
        return real_round(*args)

    monkeypatch.setattr(recorder_module.np, "round", round_then_stop)
    recorder.add(0.2, HAND, (W, H))
    recorder.wait()
    assert [t for t, _ in written[0]] == [0.1]  # yazılmakta olan listeye ekleme yapılmadı
    assert recorder._frames == []


def test_concurrent_add_and_stop_write_consistent_files(tmp_path, monkeypatch):
    recorder = LandmarkRecorder(directory=str(tmp_path), seconds=60)
    batches = []
    monkeypatch.setattr(recorder, "_write",
                        lambda path, frames, size: batches.append((frames, len(frames))))
    done = threading.Event()

    def feed():
        while not done.is_set():
            recorder.add(time.perf_counter(), HAND, (W, H))

    threads = [threading.Thread(target=feed) for _ in range(3)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(20):
            recorder.start()
            time.sleep(0.003)
            recorder.stop()
            recorder.wait()
    finally:
        done.set()
        for thread in threads:
            thread.join()
    assert len(batches) == 20
    assert all(len(frames) == count for frames, count in batches)  # yazımdan sonra büyümedi
    assert recorder._frames == []


# --- audio.py ------------------------------------------------------------------------------------

class FakeDevices:
    """Aynı anda açık akış sayısını izleyen sahte ses sürücüsü."""

    def __init__(self, analyzer, monkeypatch, loopback_error=None):
        self.open, self.most, self.opened = [], 0, []
        self.loopback_error = loopback_error
        self.gate = threading.Event()  # loopback açılışını bekletmek için
        self.gate.set()
        self.entered = threading.Event()
        monkeypatch.setattr(analyzer, "_open_mic", lambda session: self._stream("MIC"))
        monkeypatch.setattr(analyzer, "_open_loopback", self._loopback)

    def _loopback(self, session):
        self.entered.set()
        assert self.gate.wait(5)
        if self.loopback_error:
            raise self.loopback_error
        return self._stream("SYS")

    def _stream(self, name):
        devices = self

        class Stream:
            def stop(self):
                time.sleep(0.02)  # sürücü kapanışı zaman alır

            def close(self):
                devices.open.remove(self)

        stream = Stream()
        stream.name = name
        self.open.append(stream)
        self.opened.append(name)
        self.most = max(self.most, len(self.open))
        return stream


def wait_for(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "zaman aşımı"
        time.sleep(0.002)


def test_source_switch_never_overlaps_streams(monkeypatch):
    analyzer = AudioReactiveAnalyzer(source="MIC")
    devices = FakeDevices(analyzer, monkeypatch)
    analyzer.start()
    wait_for(lambda: analyzer._streaming)
    for _ in range(7):  # S tuşuna art arda basma
        analyzer.toggle_source()
        time.sleep(0.005)
    wait_for(lambda: analyzer._streaming)
    assert devices.most == 1
    assert analyzer.source == "SYS"
    assert [stream.name for stream in devices.open] == ["SYS"]
    analyzer.stop()
    wait_for(lambda: not devices.open)  # hiçbir akış sahipsiz açık kalmadı


def test_loopback_failure_falls_back_to_mic(monkeypatch):
    analyzer = AudioReactiveAnalyzer(source="SYS")
    devices = FakeDevices(analyzer, monkeypatch, loopback_error=RuntimeError("no loopback"))
    analyzer.start()
    wait_for(lambda: analyzer._streaming)
    assert (analyzer.source, analyzer.note, analyzer.error) == ("MIC", "loopback: no loopback", "")
    analyzer.stop()
    wait_for(lambda: not devices.open)


def test_stale_loopback_failure_does_not_touch_new_session(monkeypatch):
    analyzer = AudioReactiveAnalyzer(source="SYS")
    devices = FakeDevices(analyzer, monkeypatch, loopback_error=RuntimeError("late"))
    devices.gate.clear()
    analyzer.start()
    assert devices.entered.wait(5)
    analyzer.set_source("MIC")  # loopback hâlâ açılmaya çalışıyor
    devices.gate.set()
    wait_for(lambda: analyzer._streaming)
    assert (analyzer.source, analyzer.note) == ("MIC", "")
    assert devices.opened == ["MIC"]
    analyzer.stop()
    wait_for(lambda: not devices.open)


def test_closing_stream_callback_is_ignored():
    analyzer = AudioReactiveAnalyzer(noise_floor=0.0)
    samples = 0.5 * np.sin(np.arange(2048) * 0.05)
    old = analyzer._session
    analyzer._on_samples(old, samples, 44100)
    assert analyzer.get_state().available
    analyzer.stop()
    analyzer._on_samples(old, samples, 44100)
    assert analyzer.get_state() == _SILENT
    assert analyzer.rms == 0.0


# --- main.py: HUD ve yardım paneli ----------------------------------------------------------------

def record_text(monkeypatch):
    """Çizilen her yazının kutusunu (x1, y1, x2, y2) toplar."""
    boxes = []
    real = hud.put_text

    def spy(frame, text, origin, size, color, thickness=1):
        assert text.isascii()
        (width, height), base = main.cv2.getTextSize(text, main.FONT, size * config.UI_SCALE,
                                                     main.px(thickness))
        x, y = origin
        if text:
            boxes.append((x, y - height, x + width, y + base))
        real(frame, text, origin, size, color, thickness)

    monkeypatch.setattr(hud, "put_text", spy)
    return boxes


SIZES = [(1920, 1080), (1280, 720), (960, 540), (640, 360), (480, 640), (320, 240)]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("orb_mode", [True, False])
def test_hud_text_stays_inside_capsule(monkeypatch, size, orb_mode):
    width, height = size
    boxes = record_text(monkeypatch)
    regions = [config.RegionState(id=i, bbox=(10, 10, 60, 60), mode=config.MODES[0])
               for i in range(1, 4)]
    control = ControlState(locked=False, orb_mode=orb_mode, regions=regions, selected_region_idx=0,
                           orb_status="ORB PASS: CRYSTAL_TORNADO" if orb_mode else "")
    frame = np.full((height, width, 3), 200, np.uint8)
    main.draw_hud(frame, 30.0, control, vcam_on=True, audio_text="AUDIO SYS: BANDS")
    margin, bottom = main.px(16), main.px(16) + main.px(62)
    assert boxes
    for x1, y1, x2, y2 in boxes:
        assert x1 >= margin and x2 <= width - margin
        assert y1 >= margin and y2 <= bottom
    # Kapsülün dışına hiçbir piksel çizilmedi.
    frame[margin:bottom, margin:width - margin] = 200
    assert (frame == 200).all()


def test_fit_text_keeps_short_text_and_trims_long_text():
    assert main.fit_text("ACTIVE", 0.6, 500) == "ACTIVE"
    trimmed = main.fit_text("ACTIVE | ORB PASS (TORNADO)", 0.6, 120)
    assert trimmed.endswith("...") and main.text_width(trimmed, 0.6) <= 120
    assert main.fit_text("ACTIVE", 0.6, 3) == ""


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("orb_mode", [True, False])
def test_help_panel_fits_frame(monkeypatch, size, orb_mode):
    width, height = size
    boxes = record_text(monkeypatch)
    main.draw_help(np.full((height, width, 3), 200, np.uint8), orb_mode)
    title, gestures, keys_title, keys = main.help_lines(orb_mode)
    assert len(boxes) == 2 + len(gestures) + len(keys)  # hiçbir satır kaybolmadı
    for x1, y1, x2, y2 in boxes:
        assert x1 >= 0 and y1 >= 0 and x2 <= width and y2 <= height
    baselines = [box[3] for box in boxes]
    assert baselines == sorted(baselines)


# --- regionbar.py --------------------------------------------------------------------------------

def test_fired_button_is_highlighted():
    region = config.RegionState(id=1, bbox=(100, 100, 400, 400), mode=config.MODES[0])
    rects = regionbar.layout(region.bbox, (W, H))
    plain, fired = (np.zeros((H, W, 3), np.uint8) for _ in range(2))
    regionbar.draw(plain, region, rects, None, 0.0, None)
    regionbar.draw(fired, region, rects, None, 0.0, 0)
    changed = np.nonzero((plain != fired).any(axis=2))[1]
    assert changed.size
    assert changed.max() < (rects[1][0] + rects[1][2]) // 2  # diğer düğme vurgulanmadı


# --- detector.py: aynasız görüntü ----------------------------------------------------------------

def test_palm_facing_is_same_without_mirror(sample_recording):
    """MIRROR=False'ta görüntüyle birlikte hem noktalar hem MediaPipe'ın sağ/sol etiketi ters döner
    (etiket görüntüye göre verilir); iki işaret birbirini götürür, avuç yönü değişmez."""
    frames, (width, _) = load_recording(sample_recording)
    swapped = {"Left": "Right", "Right": "Left"}
    seen = set()
    for _, hands in frames:
        for side, points in hands:
            flipped = points.copy()
            flipped[:, 0] = width - 1 - flipped[:, 0]
            mirrored, plain = analyze_hand(points, side), analyze_hand(flipped, swapped[side])
            assert mirrored.palm_facing == plain.palm_facing
            seen.add(mirrored.palm_facing)
    assert True in seen


def test_one_euro_filter_is_resolution_invariant(monkeypatch):
    """1080p'deki (1.5x) hız ölçeği 720p ile aynı kesim frekansını üretir."""
    from detector import OneEuroFilter2D

    trajectory = [np.array([[100.0 + 18.0 * k, 200.0 + 6.0 * (k % 3)]], np.float32) for k in range(15)]

    monkeypatch.setattr(config, "UI_SCALE", 1.0)
    f720 = OneEuroFilter2D()
    out720 = [f720(pt, k * DT) for k, pt in enumerate(trajectory)]

    monkeypatch.setattr(config, "UI_SCALE", 1.5)
    f1080 = OneEuroFilter2D()
    out1080 = [f1080(pt * 1.5, k * DT) for k, pt in enumerate(trajectory)]

    for p720, p1080 in zip(out720, out1080):
        np.testing.assert_allclose(p1080, p720 * 1.5, atol=1e-4)


def test_virtual_cam_prefers_bgr_and_falls_back_to_rgb(monkeypatch):
    """VirtualCamera sürücü destekliyorsa BGR kareyi doğrudan (cvtColor olmadan) gönderir."""
    import sys
    import types
    import virtual_cam

    sent = []

    class FakeCam:
        device = "FakeCam"

        def __init__(self, width, height, fps, fmt=None):
            self.fmt = fmt

        def send(self, frame):
            sent.append((self.fmt, frame.copy()))

        def close(self):
            pass

    fake_mod = types.SimpleNamespace(Camera=FakeCam, PixelFormat=types.SimpleNamespace(BGR="BGR"))
    monkeypatch.setitem(sys.modules, "pyvirtualcam", fake_mod)
    monkeypatch.setattr(config, "MIRROR", config.VIRTUAL_CAM_MIRROR)

    vcam = virtual_cam.VirtualCamera()
    assert vcam.start(64, 48)
    frame = np.zeros((48, 64, 3), np.uint8)
    frame[:, :] = (10, 20, 30)  # B=10, G=20, R=30
    assert vcam.send(frame)
    assert sent[-1][0] == "BGR"
    assert tuple(sent[-1][1][0, 0]) == (10, 20, 30)
    vcam.close()

    # fmt kabul etmeyen sürücü/yedekte RGB'ye düşer
    class LegacyCam(FakeCam):
        def __init__(self, width, height, fps):
            super().__init__(width, height, fps, fmt=None)

    monkeypatch.setitem(sys.modules, "pyvirtualcam",
                        types.SimpleNamespace(Camera=LegacyCam, PixelFormat=types.SimpleNamespace(BGR="BGR")))
    vcam2 = virtual_cam.VirtualCamera()
    assert vcam2.start(64, 48)
    assert vcam2.send(frame)
    assert sent[-1][0] is None
    assert tuple(sent[-1][1][0, 0]) == (30, 20, 10)  # RGB'ye çevrildi
    vcam2.close()


# --- Faz 2 mimari değişmezleri: saf domain paketi ve CommandRegistry ----------------------------

def test_gestures_package_has_no_ui_or_cv_imports():
    """gestures/ saf alan katmanıdır: cv2, mediapipe, hud, regionbar, colorwheel import etmez."""
    import ast
    from pathlib import Path

    forbidden = {"cv2", "mediapipe", "hud", "regionbar", "colorwheel"}
    gestures_dir = Path(main.__file__).resolve().parent / "gestures"
    files = list(gestures_dir.glob("*.py"))
    assert len(files) >= 5
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = {node.module.split(".")[0]}
            else:
                continue
            assert not (names & forbidden), f"{path.name} yasaklı modül import ediyor: {names & forbidden}"


def test_command_registry_isolates_orb_and_lighting_modes():
    """CommandRegistry 'any' tuşlarını her iki modda, 'orb'/'lighting' tuşlarını yalnızca kendi modunda çalıştırır."""
    from commands import CommandRegistry

    seen = []
    reg = CommandRegistry()
    reg.register("tT", lambda: seen.append("toggle"))
    reg.register("lL", lambda: seen.append("orb_grip"), mode="orb")
    reg.register("lL", lambda: seen.append("light_lock"), mode="lighting")
    reg.register("zZ", lambda: seen.append("delete"), mode="lighting")

    assert reg.dispatch(ord("l"), orb_mode=False)
    assert reg.dispatch(ord("z"), orb_mode=False)
    assert not reg.dispatch(ord("z"), orb_mode=True)
    assert reg.dispatch(ord("l"), orb_mode=True)
    assert reg.dispatch(ord("T"), orb_mode=True)
    assert seen == ["light_lock", "delete", "orb_grip", "toggle"]
