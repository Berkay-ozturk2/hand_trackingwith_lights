"""Faz 4A testleri: soyut görüntü arka uçları (legacy/tasks), monotonik zaman damgası, atomik model indirme ve CLI."""

import ast
import io
import logging
from pathlib import Path
from types import SimpleNamespace

import mediapipe as mp
import numpy as np
import pytest

import cli
import config
import download_models
import main
from app_config import AppConfig
from gestures.classify import analyze_hand
from vision import (
    HAND_CONNECTIONS,
    HandDetectorBackend,
    HandTracker,
    LegacyHandsBackend,
    LegacySegmenterBackend,
    PersonSegmenter,
    SegmenterBackend,
    TasksHandBackend,
    TasksSegmenterBackend,
    create_hand_backend,
    create_segmenter_backend,
)
from vision.backends import _MonotonicClockMs


# --- HAND_CONNECTIONS ve mp.solutions izolasyonu ---------------------------------------------------

def test_hand_connections_match_mediapipe_legacy():
    expected = tuple(sorted(tuple(sorted(edge)) for edge in mp.solutions.hands.HAND_CONNECTIONS))
    actual = tuple(sorted(tuple(sorted(edge)) for edge in HAND_CONNECTIONS))
    assert actual == expected


def test_tracker_and_segmenter_do_not_import_mediapipe_directly():
    vision_dir = Path(main.__file__).resolve().parent / "vision"
    for filename in ("tracker.py", "segmenter.py"):
        tree = ast.parse((vision_dir / filename).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert "mediapipe" not in imported, f"{filename} doğrudan mediapipe import etmemeli"


# --- Monotonik timestamp_ms koruması ---------------------------------------------------------------

def test_monotonic_clock_ms_is_strictly_increasing_under_frozen_or_backward_clock():
    values = iter([1.0, 1.0, 1.0, 0.5, 0.2, 2.0, 2.0])
    clock = _MonotonicClockMs(lambda: next(values))
    seen = [clock.next_ms() for _ in range(7)]
    assert all(b > a for a, b in zip(seen, seen[1:])), seen
    assert seen[0] == 1000
    assert seen[5] == 2000
    assert seen[6] == 2001


# --- download_models.py atomik indirme -------------------------------------------------------------

def test_model_specs_use_landscape_segmenter_and_hand_landmarker():
    assert download_models.HAND_MODEL_FILENAME == "hand_landmarker.task"
    assert download_models.SEGMENTER_MODEL_FILENAME == "selfie_segmenter_landscape.tflite"
    assert set(download_models.MODEL_SPECS) == {
        "hand_landmarker.task",
        "selfie_segmenter_landscape.tflite",
    }
    assert "selfie_segmenter_landscape.tflite" in download_models.MODEL_SPECS["selfie_segmenter_landscape.tflite"]


def test_download_file_writes_atomically_and_skips_existing(tmp_path):
    calls = []

    def fake_open(url, timeout=30.0):
        calls.append(url)
        return io.BytesIO(b"MODEL_PAYLOAD_1234")

    target = tmp_path / "models" / "hand_landmarker.task"
    result = download_models.download_file("https://example.test/m.task", target, opener=fake_open)
    assert result == target
    assert target.read_bytes() == b"MODEL_PAYLOAD_1234"
    assert not target.with_name(f"{target.name}.tmp").exists()
    assert len(calls) == 1

    # İkinci çağrıda mevcut dosya yeniden indirilmez; force=True ile indirilir.
    download_models.download_file("https://example.test/m.task", target, opener=fake_open)
    assert len(calls) == 1
    download_models.download_file("https://example.test/m.task", target, force=True, opener=fake_open)
    assert len(calls) == 2


def test_download_file_cleans_tmp_on_interrupted_stream(tmp_path):
    class FailingResponse:
        def __init__(self):
            self._calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _size):
            self._calls += 1
            if self._calls == 1:
                return b"PARTIAL_BYTES"
            raise OSError("network dropped")

    target = tmp_path / "selfie_segmenter_landscape.tflite"
    with pytest.raises(OSError, match="network dropped"):
        download_models.download_file("https://example.test/seg.tflite", target, opener=lambda *a, **k: FailingResponse())
    assert not target.exists()
    assert not target.with_name(f"{target.name}.tmp").exists()


# --- Eksik model yönetimi ve legacy fallback -------------------------------------------------------

def test_tasks_backends_raise_clear_error_when_model_missing(tmp_path):
    missing_hand = tmp_path / "hand_landmarker.task"
    missing_seg = tmp_path / "selfie_segmenter_landscape.tflite"
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        TasksHandBackend(missing_hand, tracking_confidence=0.7, max_hands=2)
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        TasksSegmenterBackend(missing_seg)


def test_factories_warn_and_fallback_to_legacy_when_model_missing(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        hb = create_hand_backend(
            "tasks",
            tracking_confidence=0.7,
            max_hands=2,
            model_path=tmp_path / "missing.task",
        )
        sb = create_segmenter_backend("tasks", model_path=tmp_path / "missing.tflite")
    try:
        assert isinstance(hb, LegacyHandsBackend)
        assert isinstance(sb, LegacySegmenterBackend)
        assert isinstance(hb, HandDetectorBackend)
        assert isinstance(sb, SegmenterBackend)
        assert "download_models.py" in caplog.text
    finally:
        hb.close()
        sb.close()


# --- HandLandmarker handedness <-> palm_facing uyumu -----------------------------------------------

def test_tasks_hand_backend_normalizes_handedness_for_palm_facing_parity():
    """Tasks HandLandmarker ham Left/Right etiketini legacy'ye göre ters üretir; normalize edilince
    aynalı görüntüde avuç içi kameraya dönük el her iki arka uçta da palm_facing=True verir."""
    # Aynalı (MIRROR=True) görüntüde sağ el (avuç kameraya dönük):
    # bilek altta, işaret kökü sol-üstte, serçe kökü sağ-üstte -> cross > 0 -> legacy label 'Right'.
    pts_norm = np.full((21, 2), 0.5, dtype=np.float32)
    pts_norm[0] = (0.50, 0.70)   # WRIST
    pts_norm[5] = (0.44, 0.50)   # INDEX_MCP
    pts_norm[9] = (0.50, 0.48)   # MIDDLE_MCP
    pts_norm[17] = (0.56, 0.52)  # PINKY_MCP
    lm_objs = [SimpleNamespace(x=float(x), y=float(y)) for x, y in pts_norm]

    fake_result = SimpleNamespace(
        hand_landmarks=[lm_objs],
        # MediaPipe Tasks (v0.10.5+) aynı el için ham 'Left' üretir:
        handedness=[[SimpleNamespace(category_name="Left")]],
    )

    backend = object.__new__(TasksHandBackend)
    seen_ts = []

    class FakeLandmarker:
        def detect_for_video(self, _img, ts_ms):
            seen_ts.append(ts_ms)
            return fake_result

        def close(self):
            pass

    backend._landmarker = FakeLandmarker()
    backend._timestamps = _MonotonicClockMs(lambda: 1.0)

    rgb = np.zeros((180, 320, 3), np.uint8)
    raw1 = backend.detect(rgb, 1280, 720)
    raw2 = backend.detect(rgb, 1280, 720)
    assert seen_ts == [1000, 1001]  # donmuş saatte bile kesin monotonik artar
    assert len(raw1) == 1 and len(raw2) == 1
    side, pts = raw1[0]
    assert side == "Right"  # legacy sözleşmesiyle aynı
    hand = analyze_hand(pts, side)
    assert hand is not None
    assert hand.palm_facing is True


# --- Özel SegmenterBackend enjeksiyonu (Faz 4B hazırlığı) ------------------------------------------

def test_person_segmenter_accepts_custom_backend_protocol():
    class FakeSegmenter:
        def __init__(self):
            self.calls = 0
            self.closed = False

        def segment(self, rgb):
            self.calls += 1
            return np.full(rgb.shape[:2], 0.9, dtype=np.float32)

        def close(self):
            self.closed = True

    fake = FakeSegmenter()
    assert isinstance(fake, SegmenterBackend)
    seg = PersonSegmenter(interval=1, backend=fake)
    frame = np.zeros((360, 640, 3), np.uint8)
    mask = seg.process(frame)
    assert fake.calls == 1
    assert mask.shape == (360 // config.MASK_SCALE, 640 // config.MASK_SCALE)
    assert mask.dtype == np.float32 and mask.mean() > 0.95
    seg.close()
    assert fake.closed


# --- CLI ve AppConfig --vision-backend -------------------------------------------------------------

def test_cli_and_app_config_support_vision_backend(monkeypatch):
    args = cli.parse_args(["--vision-backend", "tasks"])
    assert args.vision_backend == "tasks"
    cfg = AppConfig.from_args(args, env={})
    assert cfg.camera.vision_backend == "tasks"

    monkeypatch.delenv("KAMERA_VISION_BACKEND", raising=False)
    cli.apply_environment(args)
    assert AppConfig.from_env().camera.vision_backend == "tasks"
    assert main.parse_args(["--vision-backend", "tasks"]).vision_backend == "tasks"


# --- Gerçek indirilmiş modeller varsa uçtan uca Tasks duman testi ----------------------------------

@pytest.mark.skipif(
    not (Path(config.HAND_LANDMARKER_MODEL).is_file() and Path(config.SELFIE_SEGMENTER_MODEL).is_file()),
    reason="models/ henüz indirilmemiş (python download_models.py)",
)
def test_real_tasks_backends_smoke_with_frozen_clock():
    rgb = np.zeros((180, 320, 3), np.uint8)
    frozen = lambda: 2.5
    hb = TasksHandBackend(config.HAND_LANDMARKER_MODEL, tracking_confidence=0.7, max_hands=2, clock=frozen)
    sb = TasksSegmenterBackend(config.SELFIE_SEGMENTER_MODEL, clock=frozen)
    try:
        for _ in range(5):
            assert isinstance(hb.detect(rgb, 320, 180), list)
            mask = sb.segment(rgb)
            assert mask.shape == (180, 320) and mask.dtype == np.float32
    finally:
        hb.close()
        sb.close()
