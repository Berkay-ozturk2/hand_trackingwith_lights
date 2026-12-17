"""Ortak test ayarları: proje kökünü içe aktarma yoluna ekler, örnek kaydı sağlar.

Testler kamera, mikrofon veya pencere açmaz (headless); yalnızca kayıtlı landmark'lar ve
sentetik karelerle çalışır.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SAMPLE_RECORDING = os.path.join(ROOT, "recordings", "hand_session_20261215_205331.json")


@pytest.fixture
def sample_recording():
    if not os.path.exists(SAMPLE_RECORDING):
        pytest.skip("Örnek kayıt bulunamadı: recordings/hand_session_20261215_205331.json")
    return SAMPLE_RECORDING


class FakeClock:
    """Durum makinesine verilen, elle ilerletilen saat."""

    def __init__(self, start=0.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()
