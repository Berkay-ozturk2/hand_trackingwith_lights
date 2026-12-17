"""Landmark kaydı: dosya biçimi, kaydet/oku döngüsü ve detector hattından oynatma."""
import numpy as np
import pytest

from detector import Gesture, HandState, combine
from recorder import FORMAT_VERSION, LandmarkRecorder, load_recording, replay


def test_sample_recording_loads(sample_recording):
    frames, size = load_recording(sample_recording)
    assert size == (1280, 720)
    assert len(frames) > 100
    times = [t for t, _ in frames]
    assert times == sorted(times)
    for _, hands in frames:
        for side, points in hands:
            assert side in ("Left", "Right")
            assert points.shape == (21, 2)
            assert points.dtype == np.float32


def test_replay_produces_tracked_hands(sample_recording):
    seen = set()
    count = 0
    for _, hands in replay(sample_recording):
        count += 1
        for hand in hands:
            assert isinstance(hand, HandState)
            assert hand.hand_id is not None
            assert len(hand.velocity) == 2
        seen.add(combine(hands))
    assert count > 100
    # Örnek kayıt tek el hareketlerinin hepsini içerir.
    for gesture in (Gesture.OPEN, Gesture.FIST, Gesture.DIMMER, Gesture.VICTORY,
                    Gesture.THREE, Gesture.OK_SIGN):
        assert gesture in seen


def test_recorder_round_trip(tmp_path, sample_recording):
    frames, size = load_recording(sample_recording)
    recorder = LandmarkRecorder(directory=str(tmp_path), seconds=60)
    recorder.start(now=0.0)
    for t, hands in frames[:20]:
        recorder.add(t, hands, size)
    path = recorder.stop()
    recorder.wait()

    loaded, loaded_size = load_recording(path)
    assert loaded_size == size
    assert len(loaded) == 20
    for (t1, h1), (t2, h2) in zip(frames[:20], loaded):
        assert t2 == pytest.approx(t1, abs=1e-3)
        assert [side for side, _ in h1] == [side for side, _ in h2]
        for (_, p1), (_, p2) in zip(h1, h2):
            np.testing.assert_allclose(p1, p2, atol=0.06)  # kayıt 0.1 piksele yuvarlar


def test_recorder_ignores_frames_when_inactive(tmp_path):
    recorder = LandmarkRecorder(directory=str(tmp_path))
    recorder.add(0.0, [("Right", np.zeros((21, 2)))], (1280, 720))
    assert recorder.stop() is None


def test_unsupported_version_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"version": %d, "width": 1, "height": 1, "frames": []}' % (FORMAT_VERSION + 1),
                    encoding="utf-8")
    with pytest.raises(ValueError):
        load_recording(str(path))
