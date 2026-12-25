"""Parçacık temaları (effects/butterfly.py) ve P tuşu: kamerasız testler."""
import numpy as np
import pytest

import config
import hud
import main
from detector import ControlState, GestureStateMachine
from effects import ButterflyParticleSystem
from test_shortcut_bar import Windows, run_main

W, H, DT = config.FRAME_WIDTH, config.FRAME_HEIGHT, 1 / 30
THEMES = ["BUTTERFLY", "FIREFLY", "EMBERS", "SNOW"]


def system(theme, seed=1):
    particles = ButterflyParticleSystem(seed)
    while particles.theme != theme:
        particles.cycle_theme()
    return particles


def pose(active=True):
    return ControlState(butterfly=active, butterfly_origin=(640, 360) if active else None,
                        butterfly_tips=((560, 340), (720, 340)) if active else (), flap_intensity=0.7)


def grown(theme, frames=30):
    particles = system(theme)
    for _ in range(frames):
        particles.update(DT, pose())
    return particles


def test_default_theme_and_order():
    particles = ButterflyParticleSystem()
    assert particles.theme == "BUTTERFLY"
    assert [particles.cycle_theme() for _ in range(4)] == ["FIREFLY", "EMBERS", "SNOW", "BUTTERFLY"]


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("value", [30, 150])
def test_particles_spawn_and_are_drawn_near_the_hands(theme, value):
    particles = grown(theme)
    assert particles.count >= 5
    frame = np.full((H, W, 3), value, np.uint8)
    particles.draw(frame)
    changed = (frame != value).any(axis=2)
    assert 50 < changed.sum() < 0.1 * changed.size  # yalnızca küçük kutular
    rows, columns = np.nonzero(changed)
    assert columns.min() > 420 and columns.max() < 860


@pytest.mark.parametrize("theme, direction", [("BUTTERFLY", -1), ("FIREFLY", -1), ("EMBERS", -1), ("SNOW", 1)])
def test_vertical_direction(theme, direction):
    particles = grown(theme, 10)
    count = particles.count
    before = particles._positions()[1].copy()
    for _ in range(15):  # yarım saniye, yeni üretim yok; hiçbir temanın ömrü dolmaz
        particles.update(DT, pose(False))
    moved = particles._positions()[1] - before
    assert particles.count == count > 0
    if theme == "FIREFLY":
        return  # kıvrılarak süzülür: tek tek yönü serbest
    assert (moved * direction > 0).all()
    if theme == "EMBERS":
        assert -moved.mean() > 60 * config.UI_SCALE  # hızlı yükselir


def test_firefly_drifts_slowly_and_curves_and_pulses():
    particles = system("FIREFLY")
    while particles.count < 1:
        particles.update(DT, pose())
    path, light = [], []
    for _ in range(60):
        particles.update(DT, pose(False))
        xs, ys = particles._positions()
        path.append((float(xs[0]), float(ys[0])))
        frame = np.zeros((H, W, 3), np.uint8)
        particles.draw(frame)
        light.append(int(frame.max()))
    steps = np.diff(np.array(path), axis=0)
    assert np.hypot(*steps.T).max() < 10 * config.UI_SCALE
    angles = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
    assert np.ptp(angles) > 0.5  # düz bir çizgi değil
    steady = light[15:]  # belirme bittikten sonra
    assert max(steady) > 1.5 * min(steady)


def test_snow_rotates_through_its_sprites():
    particles = system("SNOW")
    sprites = particles._theme_sprites[particles._theme][-1]
    assert len({sprite[0].tobytes() for sprite in sprites}) == len(sprites)
    # 6 kol: 60 derece dönünce kendine benzer, yatay ve dikey aynası aynıdır.
    flake = sprites[0][0].astype(int)
    assert np.abs(flake - flake[::-1]).mean() < 6 and np.abs(flake - flake[:, ::-1]).mean() < 6


def test_colors_fit_the_theme():
    def tint(theme):
        frame = np.zeros((H, W, 3), np.uint8)
        grown(theme).draw(frame)
        return frame.astype(float).sum(axis=(0, 1))

    blue, green, red = tint("EMBERS")
    assert red > green > blue
    blue, green, red = tint("SNOW")
    assert blue >= green >= red > 0.7 * blue
    blue, green, red = tint("FIREFLY")
    assert green > 1.3 * blue


def test_theme_change_keeps_living_particles():
    particles = grown("BUTTERFLY")
    count = particles.count
    particles.cycle_theme()
    particles.update(DT, pose(False))
    assert particles.count == count and set(particles._kind[:count]) == {0}
    while particles.count == count:
        particles.update(DT, pose())
    particles.draw(np.zeros((H, W, 3), np.uint8))
    assert set(particles._kind[:particles.count]) == {0, 1}


@pytest.mark.parametrize("theme", THEMES)
def test_limits_edges_and_lights_off(theme):
    particles = system(theme)
    corner = ControlState(butterfly=True, butterfly_origin=(0, 0), butterfly_tips=((W, H),), flap_intensity=1.0)
    frame = np.zeros((H, W, 3), np.uint8)
    for _ in range(200):
        particles.update(DT, corner)
        particles.draw(frame)  # kare kenarında hata vermez
        assert particles.count <= config.BUTTERFLY_MAX_COUNT
    for _ in range(200):
        particles.update(DT, pose(False))
    assert particles.count == 0  # hepsi söner
    corner.lights_off = True
    particles.update(DT, corner)
    assert particles.count == 0


# --- Tuş, bildirim ve yardım -----------------------------------------------------------------------

def test_notify_shows_and_expires(clock):
    machine = GestureStateMachine(clock=clock)
    machine.notify("PARTICLES: SNOW")
    assert machine.notice == "PARTICLES: SNOW"
    clock.advance(config.NOTICE_SECONDS + 0.1)
    assert machine.notice == ""


@pytest.mark.parametrize("args, expected", [([], ["PARTICLES: FIREFLY", "PARTICLES: EMBERS"]), (["--orb"], [])])
def test_p_key_changes_theme_only_in_lighting(monkeypatch, args, expected):
    notices, real = [], main.draw_notice
    monkeypatch.setattr(main, "draw_notice", lambda frame, text: (notices.append(text), real(frame, text)))
    run_main(monkeypatch, [ord("p"), ord("P"), 255], args, Windows())
    assert list(dict.fromkeys(notices)) == expected
    assert all(text.isascii() for text in notices)


def test_help_and_bar_texts():
    lines = hud.help_lines(False)
    text = " ".join((lines[0], *lines[1], lines[2], *lines[3]))
    assert text.isascii() and "P: particles" in text and all(theme in text for theme in THEMES)
    assert "P: particles" not in " ".join(hud.help_lines(True)[3])  # ORB PASS'te çalışmaz
    for theme in THEMES:
        assert theme.isascii()
        labels = [t for group in hud.shortcut_items(ControlState(), particles=theme) for t, _ in group]
        assert [t for t in labels if t.startswith("P:")] == (
            [] if theme == "BUTTERFLY" else [f"P:{theme.capitalize()}"])
        orb = [t for group in hud.shortcut_items(ControlState(orb_mode=True), particles=theme) for t, _ in group]
        assert not [t for t in orb if t.startswith("P:")]
