"""Komut satırı, ortam değişkenleri ve başlatıcının Tk'den bağımsız kısmı. Kamerasız testler."""
import importlib.util
import json
import os
import subprocess
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

import cli
import config
import main
import presets
from conftest import ROOT
from test_presets import app, folder  # noqa: F401  (fixture)
from test_shortcut_bar import Windows, run_main

LAUNCHER = os.path.join(ROOT, "kamera_baslatici.pyw")


def run_python(*args, **env):
    clean = {key: value for key, value in os.environ.items() if not key.startswith("KAMERA_")}
    return subprocess.run([sys.executable, *args], cwd=ROOT, env={**clean, "PYTHONUTF8": "1", **env},
                          capture_output=True, text=True, encoding="utf-8", timeout=120)


def read_config(names, **env):
    result = run_python("-c", f"import json, config; print(json.dumps([getattr(config, n) for n in {names!r}]))",
                        **env)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


# --- Komut satırı -----------------------------------------------------------------------------------

def test_new_arguments_are_parsed():
    args = main.parse_args(["--camera", "2", "--resolution", "1080p", "--audio-source", "mic", "--audio",
                            "--preset", "3", "--virtual-cam", "--orb", "--headless"])
    assert (args.camera, args.resolution, args.audio_source, args.audio, args.preset) == (
        2, "1080p", "MIC", True, 3)
    assert args.virtual_cam and args.orb and args.headless


def test_defaults_come_from_config():
    args = main.parse_args([])
    assert (args.camera, args.audio_source) == (config.CAMERA_INDEX, config.AUDIO_SOURCE)
    assert args.resolution is None and args.preset is None
    assert not (args.audio or args.virtual_cam or args.orb or args.headless)


@pytest.mark.parametrize("argv", [["--camera", "-1"], ["--camera", "x"], ["--resolution", "4k"],
                                  ["--audio-source", "USB"], ["--preset", "0"]])
def test_invalid_arguments_are_rejected(argv, capsys):
    with pytest.raises(SystemExit):
        main.parse_args(argv)


def test_every_preset_slot_is_accepted():
    assert [main.parse_args(["--preset", str(slot)]).preset for slot in presets.SLOTS] == list(presets.SLOTS)


def test_help_exits_cleanly():
    result = run_python("main.py", "--help")
    assert result.returncode == 0
    assert all(name in result.stdout for name in (
        "--camera", "--resolution", "--audio-source", "--audio", "--preset", "--virtual-cam", "--orb",
        "--headless"))


# --- Çözünürlük ve ortam değişkenleri ---------------------------------------------------------------

def test_environment_scales_config_to_1080p():
    names = ["FRAME_WIDTH", "FRAME_HEIGHT", "UI_SCALE", "WHEEL_RADIUS", "ORB_RADIUS", "CAMERA_INDEX",
             "AUDIO_SOURCE"]
    assert read_config(names) == [1280, 720, 1.0, 110, 18, 0, "SYS"]
    assert read_config(names, KAMERA_WIDTH="1920", KAMERA_HEIGHT="1080", KAMERA_CAMERA_INDEX="2",
                       KAMERA_AUDIO_SOURCE="mic") == [1920, 1080, 1.5, 165, 27, 2, "MIC"]


def test_invalid_environment_is_ignored():
    assert read_config(["FRAME_WIDTH", "FRAME_HEIGHT", "CAMERA_INDEX", "AUDIO_SOURCE"], KAMERA_WIDTH="abc",
                       KAMERA_HEIGHT="0", KAMERA_CAMERA_INDEX="-3", KAMERA_AUDIO_SOURCE="USB") == [
        1280, 720, 0, "SYS"]


def test_running_main_scales_every_module():
    """python main.py --resolution 1080p: kamera açılmadan hemen önceki ayarlar."""
    code = """
import runpy, sys, cv2
class Closed:
    def __init__(self, index, *_): self.index = index
    def set(self, *_): return True
    def isOpened(self): return False
    def release(self):
        import config, hud, lighting
        engine = lighting.VirtualLightingEngine()
        print(self.index, config.UI_SCALE, config.WHEEL_RADIUS, hud.px(100), engine.spot_position,
              config.AUDIO_SOURCE)
cv2.VideoCapture = Closed
sys.argv = ["main.py", "--resolution", "1080p", "--camera", "1", "--audio-source", "MIC"]
runpy.run_path("main.py", run_name="__main__")
"""
    result = run_python("-c", code, KAMERA_WIDTH="1280", KAMERA_HEIGHT="720")  # argüman öncelikli
    assert "1 1.5 165 150 (960.0, 540.0) MIC" in result.stdout, result.stderr
    assert "Camera 1 could not be opened" in result.stderr


def test_main_refuses_half_scaled_start():
    with pytest.raises(SystemExit, match="KAMERA_WIDTH"):
        main.main(["--resolution", "1080p" if config.FRAME_HEIGHT == 720 else "720p"])


def test_audio_argument_wins_over_a_silent_preset(app, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "CAMERA_INDEX", config.CAMERA_INDEX)  # main() değiştirir, test geri alır
    monkeypatch.setattr(config, "AUDIO_SOURCE", config.AUDIO_SOURCE)
    control = main.GestureStateMachine().state
    presets.save_preset(1, presets.capture_scene(control, (1280, 720), "SNOW", False, "BEAT"))
    presets.save_preset(2, presets.capture_scene(control, (1280, 720), "SNOW", True, "BEAT"))
    log = []
    look = lambda: log.append((app.audio.running, app.style.style_name))
    for args in (["--audio", "--preset", "1", "--camera", "3", "--audio-source", "MIC"], ["--preset", "2"],
                 ["--preset", "1"], ["--audio"]):
        run_main(monkeypatch, [look], args, Windows())
    assert log == [(True, "BEAT"), (True, "BEAT"), (False, "BEAT"), (True, "BEAT")]
    assert (config.CAMERA_INDEX, config.AUDIO_SOURCE) == (3, "MIC")


# --- Başlatıcı --------------------------------------------------------------------------------------

@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    loader = SourceFileLoader("kamera_baslatici", LAUNCHER)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


CHOSEN = {"camera": 2, "resolution": "1080p", "audio_source": "MIC", "audio": True, "preset": 4,
          "virtual_cam": True, "orb": True}


def test_command_matches_what_main_accepts(launcher):
    command = launcher.build_command("python.exe", "main.py", CHOSEN)
    assert command[:2] == ["python.exe", "main.py"]
    args = vars(main.parse_args(command[2:]))
    assert {name: args[name] for name in CHOSEN} == CHOSEN
    assert launcher.build_command("p", "m", launcher.clean_prefs(None)) == [
        "p", "m", "--camera", "0", "--resolution", "720p", "--audio-source", "SYS"]
    assert {key: cli.RESOLUTIONS[key] for key, _ in launcher.RESOLUTIONS} == cli.RESOLUTIONS


def test_prefs_survive_a_restart(launcher, tmp_path):
    path = tmp_path / "launcher_prefs.json"
    assert launcher.save_prefs(CHOSEN, path)
    assert launcher.load_prefs(path) == CHOSEN
    assert os.listdir(tmp_path) == [path.name]
    assert not launcher.save_prefs(CHOSEN, tmp_path / "yok" / "prefs.json")


@pytest.mark.parametrize("content", [None, "", "{bozuk", "[1]", '{"camera": 9, "preset": "2", "audio": 1}'])
def test_broken_prefs_fall_back_to_defaults(launcher, tmp_path, content):
    path = tmp_path / "launcher_prefs.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert launcher.load_prefs(path) == {
        "camera": 0, "resolution": "720p", "audio_source": "SYS", "audio": False, "preset": 0,
        "virtual_cam": False, "orb": False}


def test_launcher_runs_the_app_next_to_it(launcher):
    folder = Path(ROOT).resolve()
    assert launcher.MAIN == folder / "main.py" and launcher.MAIN.exists()
    assert launcher.PREFS_FILE == folder / "launcher_prefs.json"
    assert launcher.LOG_FILE == folder / "kamera_baslatici.log"
    assert (folder / "kamera.ico").exists() and (folder / "Kamera Baslat.bat").exists()


def test_own_virtual_environment_comes_before_the_parent(launcher, tmp_path):
    app_dir = tmp_path / "depo"
    app_dir.mkdir()
    assert launcher.find_python(app_dir) is None
    for folder in (tmp_path, app_dir):  # önce yalnızca üst klasörde, sonra ikisinde de var
        python = folder / ".venv" / "Scripts" / "python.exe"
        python.parent.mkdir(parents=True)
        python.touch()
        assert launcher.find_python(app_dir) == python


def test_old_prefs_are_read_until_the_first_save(launcher, tmp_path):
    old, new = tmp_path / "eski.json", tmp_path / "yeni.json"
    assert launcher.prefs_source(new, old) == new  # ikisi de yok: varsayılanlar
    launcher.save_prefs(CHOSEN, old)
    assert launcher.load_prefs(launcher.prefs_source(new, old)) == CHOSEN
    launcher.save_prefs({**CHOSEN, "camera": 1}, new)
    assert launcher.load_prefs(launcher.prefs_source(new, old))["camera"] == 1
    assert launcher.load_prefs(old) == CHOSEN  # eski dosya değişmez


def test_valid_prefs_are_kept_next_to_invalid_ones(launcher):
    cleaned = launcher.clean_prefs({"camera": True, "resolution": "1080p", "preset": 5, "fazla": 1})
    assert (cleaned["camera"], cleaned["resolution"], cleaned["preset"]) == (0, "1080p", 5)


def test_scene_list_follows_saved_presets(launcher, folder):  # noqa: F811
    assert [label for _, label in launcher.preset_options(launcher.read_presets())] == [
        "Yok (Varsayılan)", "1: (boş)", "2: (boş)", "3: (boş)", "4: (boş)", "5: (boş)"]
    presets.save_preset(2, {"name": "Toplantı"})
    presets.save_preset(5, {"name": "Çok uzun bir sahne adı, menüye sığmaz"})
    options = launcher.preset_options(launcher.read_presets())
    assert options[2] == (2, "2: Toplantı")
    assert options[5][1].endswith("…") and len(options[5][1]) <= 29
