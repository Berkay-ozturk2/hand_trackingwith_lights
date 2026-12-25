"""Hareket durum makinesi (detector.GestureStateMachine): gerçek kayıtla uçtan uca ve temel komutlar."""
import pytest

import config
from detector import ControlState, GestureStateMachine
from recorder import load_recording, replay


def check_state(state):
    assert isinstance(state, ControlState)
    assert 0 <= state.mode_index < len(config.MODES)
    assert 0.0 <= state.dimmer <= 1.0
    for value in (state.hover_progress, state.toolbar_progress, state.framing_progress,
                  state.hold_progress, state.clear_progress, state.three_progress,
                  state.lantern_ring_progress, state.flap_intensity):
        assert 0.0 <= value <= 1.0
    assert state.hold_label.isascii()  # HUD yazıları ASCII olmalı (cv2.putText)
    assert state.orb_status.isascii()


def run_recording(path, clock, machine):
    _, size = load_recording(path)
    states = []
    for t, hands in replay(path):
        clock.now = t
        states.append(machine.update(hands, size))
    return states


def test_starts_with_configured_lock(clock):
    machine = GestureStateMachine(clock=clock)
    assert machine.state.locked is config.START_LOCKED


def test_recording_runs_through_locked_machine(sample_recording, clock):
    machine = GestureStateMachine(clock=clock)
    if not machine.state.locked:
        machine.toggle_lock()
    for state in run_recording(sample_recording, clock, machine):
        check_state(state)
    # Kilitliyken yalnızca Shaka işlenir; kayıtta Shaka yok, ışık ayarları değişmemeli.
    assert machine.state.locked
    assert machine.state.regions == []


def test_recording_runs_through_unlocked_machine(sample_recording, clock):
    machine = GestureStateMachine(clock=clock)
    if machine.state.locked:
        machine.toggle_lock()
    assert not machine.state.locked
    for state in run_recording(sample_recording, clock, machine):
        check_state(state)


def test_orb_mode_ignores_lighting_gestures(sample_recording, clock):
    machine = GestureStateMachine(clock=clock)
    if machine.state.locked:
        machine.toggle_lock()
    machine.set_orb_mode(True)
    before = (machine.state.mode_index, machine.state.dimmer, machine.state.lights_off)
    for state in run_recording(sample_recording, clock, machine):
        check_state(state)
    assert machine.state.orb_mode
    assert (machine.state.mode_index, machine.state.dimmer, machine.state.lights_off) == before


def test_empty_frames_keep_state_valid(clock):
    machine = GestureStateMachine(clock=clock)
    for _ in range(300):
        clock.advance(1 / 30)
        check_state(machine.update([]))


def test_toggle_lock_flips(clock):
    machine = GestureStateMachine(clock=clock)
    start = machine.state.locked
    machine.toggle_lock()
    assert machine.state.locked is not start
    machine.toggle_lock()
    assert machine.state.locked is start


def test_clear_rois_empties_regions(clock):
    machine = GestureStateMachine(clock=clock)
    machine.clear_rois()
    assert machine.state.regions == []
    assert machine.state.selected_region_idx is None


# --- Klavye: N (mod) ve +/- (parlaklık) ------------------------------------------------------------

def machine_with_regions(clock):
    machine = GestureStateMachine(clock=clock)
    machine.state.regions = [config.RegionState(id=i, bbox=(0, 0, 90, 90), mode=config.MODES[0])
                             for i in (1, 2)]
    machine.state.selected_region_idx = 1
    return machine


def test_cycle_mode_changes_scene_and_undo_restores(clock):
    machine = GestureStateMachine(clock=clock)
    state = machine.state
    state.custom_rgb, state.wheel_pick = (10, 20, 30), (4, 5)
    machine.cycle_mode()
    assert (state.mode_index, state.custom_rgb, state.wheel_pick) == (1, None, None)
    assert machine.undo()
    assert (state.mode_index, state.custom_rgb) == (0, (10, 20, 30))
    for _ in config.MODES:
        machine.cycle_mode()
    assert state.mode_index == 0  # başa döner


def test_cycle_mode_changes_only_selected_region(clock):
    machine = machine_with_regions(clock)
    machine.state.regions[1].custom_rgb = (1, 2, 3)
    machine.cycle_mode()
    first, second = machine.state.regions
    assert (second.mode, second.custom_rgb) == (config.MODES[1], None)
    assert first.mode is config.MODES[0] and machine.state.mode_index == 0
    machine.undo()
    assert machine.state.regions[1].mode == config.MODES[0]
    assert machine.state.regions[1].custom_rgb == (1, 2, 3)


def test_adjust_dimmer_scene_limits_and_undo(clock):
    machine = GestureStateMachine(clock=clock)
    state = machine.state
    machine.adjust_dimmer(0.10)  # zaten tavanda: boş geri alma adımı oluşmaz
    assert state.dimmer == 1.0 and not machine.undo()
    machine.adjust_dimmer(-0.10)
    assert state.dimmer == pytest.approx(0.9)
    clock.now += config.UNDO_COALESCE_SECONDS + 0.1
    for _ in range(20):
        machine.adjust_dimmer(-0.10)
    assert state.dimmer == config.DIMMER_MIN
    machine.undo()  # art arda basışlar tek adımdır
    assert state.dimmer == pytest.approx(0.9)
    machine.undo()
    assert state.dimmer == 1.0
    machine.adjust_dimmer(-0.10)
    machine.adjust_dimmer(0.50)
    assert state.dimmer == 1.0


def test_adjust_dimmer_changes_only_selected_region(clock):
    machine = machine_with_regions(clock)
    machine.adjust_dimmer(-0.10)
    assert [r.brightness for r in machine.state.regions] == [1.0, pytest.approx(0.9)]
    assert machine.state.dimmer == 1.0
    machine.undo()
    assert [r.brightness for r in machine.state.regions] == [1.0, 1.0]


def test_keyboard_light_controls_do_nothing_when_lights_are_off(clock):
    machine = machine_with_regions(clock)
    machine.toggle_lights()
    for index in (1, None):
        machine.state.selected_region_idx = index
        machine.cycle_mode()
        machine.adjust_dimmer(-0.10)
    assert machine.state.mode_index == 0 and machine.state.dimmer == 1.0
    assert all(r.mode is config.MODES[0] and r.brightness == 1.0 for r in machine.state.regions)
    assert not machine.undo()
