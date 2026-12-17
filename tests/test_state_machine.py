"""Hareket durum makinesi (detector.GestureStateMachine): gerçek kayıtla uçtan uca ve temel komutlar."""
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
