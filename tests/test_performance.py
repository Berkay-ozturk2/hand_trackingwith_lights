"""Işık motoru performansı: 1280x720 karede p95 kare süresi 33 ms altında (≈30 FPS).

Süreler makineye bağlıdır. Yavaş bir makinede (ör. CI) atlamak için:
    set SKIP_PERF=1   (Windows)   /   SKIP_PERF=1 pytest   (Linux/macOS)
Sınırı değiştirmek için PERF_P95_MS ortam değişkeni kullanılabilir.
"""
import os
import time

import numpy as np
import pytest

import config
from detector import ControlState
from lighting import VirtualLightingEngine

P95_LIMIT_MS = float(os.environ.get("PERF_P95_MS", 33.0))
WARMUP = 10
FRAMES = 60

pytestmark = pytest.mark.skipif(os.environ.get("SKIP_PERF") == "1",
                                reason="SKIP_PERF=1: performans testleri atlandı")


def synthetic_frame(seed=0):
    rng = np.random.default_rng(seed)
    frame = rng.integers(0, 256, (config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), dtype=np.uint8)
    return frame


def p95_ms(engine, frame, control, **kwargs):
    for _ in range(WARMUP):
        engine.apply(frame, control, **kwargs)
    times = []
    for _ in range(FRAMES):
        start = time.perf_counter()
        engine.apply(frame, control, **kwargs)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times, 95))


def test_output_shape_and_dtype():
    engine = VirtualLightingEngine()
    frame = synthetic_frame()
    out = engine.apply(frame, ControlState())
    assert out.shape == (config.FRAME_HEIGHT, config.FRAME_WIDTH, 3)
    assert out.dtype == np.uint8
    assert out is not frame


def test_input_frame_is_not_modified():
    engine = VirtualLightingEngine()
    frame = synthetic_frame()
    copy = frame.copy()
    engine.apply(frame, ControlState())
    np.testing.assert_array_equal(frame, copy)


@pytest.mark.perf
@pytest.mark.parametrize("mode_index", range(len(config.MODES)))
def test_every_mode_meets_frame_budget(mode_index):
    engine = VirtualLightingEngine()
    control = ControlState(mode_index=mode_index)
    assert p95_ms(engine, synthetic_frame(), control) < P95_LIMIT_MS


@pytest.mark.perf
def test_spot_meets_frame_budget():
    engine = VirtualLightingEngine()
    control = ControlState(spot_active=True,
                           spot_center=(config.FRAME_WIDTH / 2, config.FRAME_HEIGHT / 2))
    assert p95_ms(engine, synthetic_frame(), control) < P95_LIMIT_MS


@pytest.mark.perf
def test_low_light_with_person_mask_meets_frame_budget():
    engine = VirtualLightingEngine()
    mask = np.zeros((config.FRAME_HEIGHT // 4, config.FRAME_WIDTH // 4), dtype=np.float32)
    mask[40:140, 120:200] = 1.0
    p95 = p95_ms(engine, synthetic_frame(), ControlState(), person_mask=mask, low_light=0.8)
    assert p95 < P95_LIMIT_MS
