"""Görsel katmanların çizim süresi: 1280x720 sentetik karede p95.

Işık motoru ve birleşik ağır kare PERF_P95_MS (33 ms), tek tek katmanlar PERF_LAYER_P95_MS (8 ms,
kare bütçesinin yaklaşık dörtte biri) altında kalmalıdır. İkisi de ortam değişkeniyle değiştirilebilir;
SKIP_PERF=1 hepsini atlar. Ölçüme katmanın update ve draw adımları girer, karenin kopyalanması girmez.
"""
import os
import time

import cv2
import numpy as np
import pytest

import config
from audio import AudioState
from detector import ControlState, HandState
from effects import (BackAuraSystem, ButterflyParticleSystem, LightOrbSystem, LightPaintSystem,
                     PlasmaArcSystem)
from lighting import VirtualLightingEngine
from main import render_scene
from test_performance import FRAMES, P95_LIMIT_MS, WARMUP, synthetic_frame

LAYER_LIMIT_MS = float(os.environ.get("PERF_LAYER_P95_MS", 8.0))
W, H, DT = config.FRAME_WIDTH, config.FRAME_HEIGHT, 1 / 30

pytestmark = [pytest.mark.perf,
              pytest.mark.skipif(os.environ.get("SKIP_PERF") == "1",
                                 reason="SKIP_PERF=1: performans testleri atlandı")]


def person_mask():
    """Baş ve omuzlardan oluşan yumuşak kenarlı kişi maskesi."""
    height, width = H // config.MASK_SCALE, W // config.MASK_SCALE
    mask = np.zeros((height, width), np.float32)
    cv2.circle(mask, (width // 2, round(0.39 * height)), round(0.13 * height), 1.0, -1)
    cv2.ellipse(mask, (width // 2, height), (round(0.22 * width), round(0.42 * height)), 0, 180, 360, 1.0, -1)
    return cv2.GaussianBlur(mask, (5, 5), 0)


def loud(i):
    """Dolu spektrumlu yüksek ses; her sekiz karede yeni bas vuruşu."""
    return AudioState(level=0.8, bass=0.9, mid=0.7, treble=0.6, beat=i % 8 < 3, beat_id=1 + i // 8,
                      available=True, spectrum=(0.8,) * config.AUDIO_SPECTRUM_BANDS)


def hand(hand_id, x, y, index_only=False):
    points = np.full((21, 2), (x, y), np.float32)
    points[8] = (x, y - 80)
    return HandState(finger_count=1 if index_only else 5,
                     fingers=(False, True, False, False, False) if index_only else (True,) * 5,
                     pinch_ratio=1.0, points=points, reference=100.0, is_pinching=False, finger_gap=0.5,
                     is_fingers_together=False, is_fingers_spread=not index_only, hand_id=hand_id)


def two_hands(i):
    sway = 40 * np.sin(0.2 * i)
    return [hand(1, 0.3 * W, 0.5 * H + sway), hand(2, 0.7 * W, 0.5 * H - sway)]


def check(step, limit, record_property):
    """step(i, frame) süresinin p95'ini ölçer; sonuç hata iletisinde ve junit çıktısında görünür."""
    clean, times = synthetic_frame(), []
    for i in range(WARMUP + FRAMES):
        frame = clean.copy()
        start = time.perf_counter()
        step(i, frame)
        if i >= WARMUP:
            times.append((time.perf_counter() - start) * 1000)
    p95 = float(np.percentile(times, 95))
    record_property("p95_ms", round(p95, 2))
    print(f"p95 = {p95:.2f} ms (sınır {limit:.0f} ms)")
    assert p95 < limit


def test_strong_bokeh_with_split_rim(record_property):
    engine, mask = VirtualLightingEngine(), person_mask()
    control = ControlState(bokeh="STRONG", split_rim=True)
    check(lambda i, frame: engine.apply(frame, control, person_mask=mask), P95_LIMIT_MS, record_property)


@pytest.mark.parametrize("mode", ["AURA", "SPECTRUM", "WAVE"])
def test_back_aura(mode, record_property):
    aura, mask, control = BackAuraSystem(), person_mask(), ControlState(back_aura=mode)

    def step(i, frame):
        aura.update(DT, control, mask, loud(i))
        aura.draw(frame, mask)

    check(step, LAYER_LIMIT_MS, record_property)
    assert aura.levels[mode] > 0.9


@pytest.mark.parametrize("theme", ["FIREFLY", "EMBERS", "SNOW"])
def test_particles(theme, record_property):
    particles = ButterflyParticleSystem(1)
    particles.set_theme(theme)
    control = ControlState(butterfly=True, butterfly_origin=(W / 2, H / 2), flap_intensity=1.0,
                           butterfly_tips=((0.44 * W, 0.47 * H), (0.56 * W, 0.47 * H)))
    for _ in range(150):  # beş saniye: üretim ve sönme dengelenir
        particles.update(DT, control)

    def step(i, frame):
        particles.update(DT, control)
        particles.draw(frame)

    check(step, LAYER_LIMIT_MS, record_property)
    assert particles.count > 0.6 * config.BUTTERFLY_MAX_COUNT


def test_plasma_arc_with_beats(record_property):
    arc, control = PlasmaArcSystem(), ControlState()
    arc.toggle()

    def step(i, frame):
        arc.update(DT, control, two_hands(i), loud(i))
        arc.draw(frame)

    check(step, LAYER_LIMIT_MS, record_property)
    assert arc.level > 0.8


@pytest.mark.parametrize("mode", ["FADE", "HOLD"])
def test_dense_light_painting(mode, record_property):
    paint, control = LightPaintSystem(), ControlState(paint_mode=mode)

    def pen(i):  # kareyi dolduran, sürekli uzayan eğri
        return [hand(1, W * (0.5 + 0.4 * np.sin(0.11 * i)), H * (0.55 + 0.35 * np.sin(0.17 * i)), True)]

    before = 100 if mode == "FADE" else 400  # FADE'de eski noktalar 3,5 saniyede silinir
    substeps = 4 if mode == "FADE" else 1  # yoğun iz: kare başına birden çok kalem örneği
    for i in range(before * substeps):
        paint.update(DT / substeps, control, pen(i / substeps))

    def step(i, frame):
        for part in range(substeps):
            paint.update(DT / substeps, control, pen(before + i + part / substeps), loud(i))
        paint.draw(frame)

    check(step, LAYER_LIMIT_MS, record_property)
    assert sum(len(stroke.points) for stroke in paint.strokes) >= 300


def test_heavy_combined_frame(record_property):
    """Ana döngünün çizim sırası: bulanıklık, çift kenar ışığı, neon dalga ve plazma arkı birlikte."""
    engine, orb, particles = VirtualLightingEngine(), LightOrbSystem(), ButterflyParticleSystem(1)
    aura, arc, mask = BackAuraSystem(), PlasmaArcSystem(), person_mask()
    control = ControlState(bokeh="STRONG", split_rim=True, back_aura="WAVE")
    arc.toggle()

    def step(i, frame):
        render_scene(engine, orb, particles, frame, control, two_hands(i), DT, person_mask=mask,
                     audio_state=loud(i), back_aura=aura, plasma=arc)

    check(step, P95_LIMIT_MS, record_property)
    assert aura.levels["WAVE"] > 0.9 and arc.level > 0.8
