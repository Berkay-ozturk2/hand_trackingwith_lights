"""Sahne presetleri: dosya, ölçekleme, geri alma ve F1-F5 tuşları. Kamerasız testler."""
import json
import os

import pytest

import config
import hud
import main
import presets
from detector import ControlState
from test_shortcut_bar import Windows, run_main

HD, FULL_HD = (1280, 720), (1920, 1080)
PREFERENCES = ("SNOW", True, "BANDS")
F1, X11_F1, SHIFT = 0x700000, 0xFFBE, 0x10000


def rich_scene():
    """Dikdörtgen ve eliptik bölgeli, bütün tercihleri varsayılandan farklı sahne."""
    return ControlState(
        mode_index=2, dimmer=0.6, custom_rgb=(10, 200, 30), bokeh="STRONG", back_aura="WAVE",
        split_rim=False, regions=[
            config.RegionState(1, (128, 72, 640, 360), config.MODES[1], brightness=0.4),
            config.RegionState(3, (700, 300, 1279, 719), config.MODES[3], (255, 0, 90), 0.8, False,
                               "ellipse")])


def scene_values(state):
    return (state.mode_index, state.lights_off, state.dimmer, state.custom_rgb, state.bokeh,
            state.back_aura, state.split_rim, state.regions)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Kullanıcının kendi presetlerine dokunulmaz."""
    monkeypatch.setattr(presets, "PRESET_DIR", str(tmp_path / "presets"))
    return tmp_path / "presets"


def write(folder, slot, content):
    folder.mkdir(exist_ok=True)
    text = content if isinstance(content, str) else json.dumps(content)
    (folder / f"slot_{slot}.json").write_text(text, encoding="utf-8")


# --- Dosya ------------------------------------------------------------------------------------------

def test_scene_moves_from_720p_to_1080p(folder):
    control = rich_scene()
    presets.save_preset(2, presets.capture_scene(control, HD, *PREFERENCES))
    scene = presets.load_preset(2)
    assert os.listdir(folder) == ["slot_2.json"]  # geçici dosya kalmadı
    assert json.loads((folder / "slot_2.json").read_text(encoding="utf-8"))["version"] == 1
    assert scene["name"] == "Preset 2"
    assert (scene["mode_name"], scene["lights_off"], scene["dimmer"], scene["custom_rgb"]) == (
        config.MODES[2].name, False, 0.6, (10, 200, 30))
    assert (scene["bokeh"], scene["back_aura"], scene["split_rim"]) == ("STRONG", "WAVE", False)
    assert (scene["particle_theme"], scene["audio_on"], scene["audio_style"]) == PREFERENCES

    assert presets.scene_regions(scene, HD) == control.regions
    first, second = presets.scene_regions(scene, FULL_HD)
    assert first.bbox == (192, 108, 960, 540)
    assert second.bbox == (1050, 450, 1918, 1078)
    assert (second.id, second.shape, second.mode, second.custom_rgb, second.brightness, second.enabled) == (
        3, "ellipse", config.MODES[3], (255, 0, 90), 0.8, False)


@pytest.mark.parametrize("content", ["", "{bozuk", "[]", "null", '{"version": 2}', "{}", "[" * 100000])
def test_unreadable_files_are_rejected(folder, content, capsys):
    write(folder, 1, content)
    assert presets.load_preset(1) is None
    assert "UYARI" in capsys.readouterr().out
    assert not presets.list_presets()[0]["filled"]


def test_empty_slot_and_listing(folder, capsys):
    assert presets.load_preset(4) is None
    assert capsys.readouterr().out == ""  # boş yuva hata değildir
    write(folder, 3, {"version": 1, "name": "Toplantı"})
    listed = presets.list_presets()
    assert [entry["slot"] for entry in listed] == [1, 2, 3, 4, 5]
    assert [entry["name"] for entry in listed] == [None, None, "Toplantı", None, None]
    assert [entry["filled"] for entry in listed] == [False, False, True, False, False]
    for slot in (0, 6):
        with pytest.raises(ValueError):
            presets.load_preset(slot)


def test_unknown_values_fall_back_to_defaults(folder):
    write(folder, 1, '''{"version": 1, "mode_name": "Disco", "lights_off": "yes", "dimmer": NaN,
        "custom_rgb": [1, 2], "bokeh": [], "back_aura": 5, "particle_theme": null, "audio_style": "X",
        "regions": [7, {"bbox_norm": [0, 0, 1]}, {"bbox_norm": [0.5, 0, 0.5, 1]},
            {"id": 2, "bbox_norm": [-1, 0.5, 9, 1], "mode_name": "Disco", "shape": "star", "brightness": -4,
             "custom_rgb": [300, -5, 7]},
            {"id": 2, "bbox_norm": [0, 0, 0.5, 0.5], "brightness": 1e999}]}''')
    scene = presets.load_preset(1)
    assert scene["mode_name"] == config.MODES[0].name
    assert (scene["lights_off"], scene["dimmer"], scene["custom_rgb"]) == (False, 1.0, None)
    assert (scene["bokeh"], scene["back_aura"], scene["particle_theme"], scene["audio_style"]) == (
        "OFF", "OFF", "BUTTERFLY", "PULSE")
    first, second = presets.scene_regions(scene, HD)
    assert first == config.RegionState(2, (0, 360, 1279, 719), config.MODES[0], (255, 0, 7),
                                       config.DIMMER_MIN)
    assert second == config.RegionState(1, (0, 0, 640, 360), config.MODES[0])


def test_failed_write_keeps_the_old_preset(folder, monkeypatch):
    presets.save_preset(1, {"name": "Eski"})

    def fail(*_):
        raise OSError("disk dolu")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        presets.save_preset(1, {"name": "Yeni"})
    assert presets.load_preset(1)["name"] == "Eski"
    assert os.listdir(folder) == ["slot_1.json"]


# --- Tuşlar -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("slot", range(1, 6))
def test_function_keys_select_slots(slot):
    for base in (F1 + ((slot - 1) << 16), X11_F1 + slot - 1, 0x100000 + X11_F1 + slot - 1):  # NumLock açık
        assert presets.decode_preset_key(base, False) == (slot, False)
        assert presets.decode_preset_key(base, True) == (slot, True)
    assert presets.decode_preset_key(SHIFT + X11_F1 + slot - 1) == (slot, True)


@pytest.mark.parametrize("shift", [False, True])
def test_other_keys_are_not_presets(shift):
    ordinary = [-1, *range(256)]
    numlock = [0x100000 + ord(key) for key in "mMnpt15"]
    special = [0x6F0000, 0x750000, 0x250000, 0x2E0000, X11_F1 - 1, X11_F1 + 5]  # F6, oklar, Delete
    assert not any(presets.decode_preset_key(key, shift) for key in ordinary + numlock + special)


# --- Uygulama ---------------------------------------------------------------------------------------

class Audio:
    """Ses aygıtı açmayan çözümleyici."""

    def __init__(self):
        self.source, self.running = "SYS", False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def get_state(self):
        from audio import _SILENT
        return _SILENT

    def __getattr__(self, name):
        return ""


@pytest.fixture
def app(folder, monkeypatch):
    """main()'in kullandığı nesneler: durum makinesi, parçacıklar, ses, stil ve Shift tuşu."""
    class App:
        machine, particles = main.GestureStateMachine(), main.ButterflyParticleSystem()
        audio, style, shift = Audio(), main.AudioLightMapper(), False

        def snapshot(self):
            return (*scene_values(self.machine.state), self.particles.theme, self.audio.running,
                    self.style.style_name)

    app = App()
    monkeypatch.setattr(main, "GestureStateMachine", lambda: app.machine)
    monkeypatch.setattr(main, "ButterflyParticleSystem", lambda: app.particles)
    monkeypatch.setattr(main, "AudioReactiveAnalyzer", lambda: app.audio)
    monkeypatch.setattr(main, "AudioLightMapper", lambda: app.style)
    monkeypatch.setattr(main, "shift_pressed", lambda: app.shift)
    monkeypatch.setattr(main, "draw_audio_debug", lambda *_: None)
    monkeypatch.setattr(main, "audio_hud_text", lambda *_: "")
    return app


def test_keys_save_load_and_undo_the_whole_scene(app, monkeypatch):
    presets.save_preset(1, presets.capture_scene(rich_scene(), HD, *PREFERENCES))
    log = []
    look = lambda: log.append((app.machine.notice, app.snapshot()))
    shift = lambda: setattr(app, "shift", not app.shift)
    assert app.machine.state.locked
    sent, _, _ = run_main(monkeypatch, [
        look, F1, look, F1, ord("u"), look,  # tuş tekrarı da tek adımda geri alınır
        F1 + 0x20000, look, F1, shift, F1 + 0x40000, shift, look], ["--virtual-cam"], Windows())
    notices, scenes = zip(*log)
    assert notices == ("", "PRESET 1 LOADED", "UNDO", "PRESET 3 EMPTY", "PRESET 5 SAVED")
    assert scenes[1] == (*scene_values(rich_scene()), *PREFERENCES)
    assert scenes[0] == scenes[2] == scenes[3] != scenes[1]
    first, fifth = presets.load_preset(1), presets.load_preset(5)
    assert {**fifth, "name": ""} == {**first, "name": ""}
    assert app.machine.state.locked
    assert {frame.shape for frame in sent} == {(720, 1280, 3)}  # yayın kesilmedi
    assert len(sent) == 14


def test_corrupt_slot_and_failed_save_are_reported(app, folder, monkeypatch):
    write(folder, 2, "{bozuk")
    log = []
    look = lambda: log.append(app.machine.notice)

    def block_folder():
        monkeypatch.setattr(presets, "PRESET_DIR", str(folder / "slot_2.json"))  # klasör değil, dosya
        app.shift = True

    before = app.snapshot()
    run_main(monkeypatch, [F1 + 0x10000, look, block_folder, F1, look], windows=Windows())
    assert log == ["PRESET 2 INVALID", "PRESET 1 SAVE FAILED"]
    assert app.snapshot() == before


def test_preset_argument(app, monkeypatch, capsys):
    presets.save_preset(4, presets.capture_scene(rich_scene(), HD, *PREFERENCES))
    log = []
    look = lambda: log.append(app.snapshot())
    run_main(monkeypatch, [look], ["--preset", "4"], Windows())
    assert log == [(*scene_values(rich_scene()), *PREFERENCES)]
    assert not app.audio.running  # çıkışta ses kapanır
    run_main(monkeypatch, [255], ["--preset", "5"], Windows())
    assert "Preset 5: EMPTY" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main.parse_args(["--preset", "6"])


def test_loading_during_a_move_places_the_region_first(clock):
    machine = main.GestureStateMachine(clock=clock)
    state = machine.state
    state.regions, state.selected_region_idx = [rich_scene().regions[0]], 0
    machine._start_move(state.regions[0])
    machine.load_scene({"lights_off": True}, [], "preset1")
    assert state.moving_region_id is None and state.selected is None and state.lights_off
    machine.undo()
    assert not state.lights_off and state.regions == [rich_scene().regions[0]]


@pytest.mark.parametrize("orb_mode", [False, True])
def test_help_lists_preset_keys(orb_mode):
    text = " ".join(hud.help_lines(orb_mode)[3])
    assert text.isascii() and "F1-F5" in text and "Shift+F1-F5" in text
