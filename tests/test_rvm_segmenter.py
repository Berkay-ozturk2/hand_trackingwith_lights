"""Faz 4B testleri: opsiyonel Robust Video Matting (RVM ONNX) studio segmenter arka ucu."""

import io
import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import cli
import download_models
import main
from app_config import AppConfig
from vision import (
    LegacySegmenterBackend,
    PersonSegmenter,
    RvmSegmenterBackend,
    SegmenterBackend,
    create_segmenter_backend,
)
from vision.rvm import _select_providers


def _install_fake_ort(monkeypatch, *, tensor_type="tensor(float32)", providers=("DmlExecutionProvider", "CPUExecutionProvider")):
    """onnxruntime paketini sahte bir InferenceSession ile taklit eder."""
    captured = []

    class FakeSession:
        def __init__(self, path, providers=None):
            self.path = path
            self._providers = list(providers or ["CPUExecutionProvider"])
            self.step = 0

        def get_providers(self):
            return self._providers

        def get_inputs(self):
            return [SimpleNamespace(name="src", type=tensor_type)]

        def run(self, output_names, inputs):
            self.step += 1
            captured.append((output_names, {k: (v.shape, v.dtype, v.copy()) for k, v in inputs.items()}))
            h, w = inputs["src"].shape[2:]
            dtype = inputs["src"].dtype
            pha = np.full((1, 1, h, w), 0.30, dtype=dtype)  # ince saç alfa değeri (< MASK_LOW=0.50)
            recs = [np.full((1, 4, max(h // 4, 1), max(w // 4, 1)), float(self.step + i), dtype=dtype)
                    for i in range(4)]
            return [pha, *recs]

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: list(providers),
        InferenceSession=FakeSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    return captured


def test_select_providers_prefers_gpu_then_cpu():
    assert _select_providers(["CPUExecutionProvider", "DmlExecutionProvider"]) == [
        "DmlExecutionProvider", "CPUExecutionProvider",
    ]
    assert _select_providers(["CPUExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider"])[0] == (
        "CUDAExecutionProvider"
    )
    assert _select_providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]


@pytest.mark.parametrize("tensor_type,expected_dtype", [
    ("tensor(float32)", np.float32),
    ("tensor(float16)", np.float16),
])
def test_rvm_backend_handles_fp32_fp16_recurrent_state_and_resize_reset(monkeypatch, tmp_path, tensor_type, expected_dtype):
    captured = _install_fake_ort(monkeypatch, tensor_type=tensor_type)
    model_file = tmp_path / "rvm.onnx"
    model_file.write_bytes(b"FAKE_ONNX")

    backend = RvmSegmenterBackend(model_file, downsample_ratio=0.5)
    assert isinstance(backend, SegmenterBackend)
    assert backend.is_matte is True
    assert backend.provider == "DmlExecutionProvider"

    rgb1 = np.full((180, 320, 3), 255, dtype=np.uint8)
    mask1 = backend.segment(rgb1)
    assert mask1.shape == (180, 320) and mask1.dtype == np.float32
    np.testing.assert_allclose(mask1, 0.30, atol=1e-3)

    # İlk kare: r1i..r4i (1,1,1,1) sıfır, src ve r*i model hassasiyetinde, downsample_ratio HER ZAMAN float32!
    out_names, inp1 = captured[0]
    assert out_names == ["pha", "r1o", "r2o", "r3o", "r4o"]
    assert inp1["src"][0] == (1, 3, 180, 320) and inp1["src"][1] == expected_dtype
    assert inp1["r1i"][0] == (1, 1, 1, 1) and inp1["r1i"][1] == expected_dtype
    assert inp1["downsample_ratio"][1] == np.float32
    assert float(inp1["downsample_ratio"][2][0]) == pytest.approx(0.5)

    # İkinci kare (aynı boyut): r1o..r4o -> r1i..r4i olarak aktarılır.
    backend.segment(rgb1)
    _, inp2 = captured[1]
    assert inp2["r1i"][0] == (1, 4, 45, 80)
    assert float(inp2["r1i"][2].flat[0]) == pytest.approx(1.0)

    # Üçüncü kare (farklı çözünürlük): tekrarlamalı bellek otomatik sıfırlanır.
    rgb_big = np.zeros((270, 480, 3), dtype=np.uint8)
    mask3 = backend.segment(rgb_big)
    assert mask3.shape == (270, 480)
    _, inp3 = captured[2]
    assert inp3["r1i"][0] == (1, 1, 1, 1)
    backend.close()


def test_person_segmenter_preserves_continuous_hair_alpha_for_rvm_matte(monkeypatch, tmp_path):
    """is_matte=True arka ucu (RVM) MASK_LOW=0.50 ile ezilmeden 0.30 saç alfa değerini korur."""
    _install_fake_ort(monkeypatch)
    model_file = tmp_path / "rvm.onnx"
    model_file.write_bytes(b"FAKE_ONNX")

    rvm = RvmSegmenterBackend(model_file)
    seg = PersonSegmenter(interval=1, backend=rvm)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    mask = seg.process(frame)
    assert mask.shape == (180, 320) and mask.dtype == np.float32
    np.testing.assert_allclose(mask, 0.30, atol=1e-3)
    seg.close()


def test_rvm_missing_model_and_missing_onnxruntime_fallback(monkeypatch, tmp_path, caplog):
    missing = tmp_path / "missing_rvm.onnx"
    with pytest.raises(FileNotFoundError, match="download_models.py --rvm"):
        RvmSegmenterBackend(missing)

    existing = tmp_path / "exists.onnx"
    existing.write_bytes(b"ONNX")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ImportError, match="onnxruntime"):
        RvmSegmenterBackend(existing)

    # Fabrika işlevi uyarı loglayıp sessizce MediaPipe yedeğine düşer.
    with caplog.at_level(logging.WARNING):
        fallback = create_segmenter_backend("rvm", model_path=missing)
    try:
        assert isinstance(fallback, (LegacySegmenterBackend, SegmenterBackend))
        assert not isinstance(fallback, RvmSegmenterBackend)
        assert "download_models.py --rvm" in caplog.text
    finally:
        fallback.close()


def test_download_all_includes_rvm_only_when_requested(tmp_path):
    opener = lambda url, timeout=30.0: io.BytesIO(b"DATA")
    default_files = download_models.download_all(tmp_path / "a", opener=opener)
    assert set(default_files) == {"hand_landmarker.task", "selfie_segmenter_landscape.tflite"}
    with_rvm = download_models.download_all(tmp_path / "b", include_rvm=True, opener=opener)
    assert "rvm_mobilenetv3_fp32.onnx" in with_rvm


def test_cli_and_app_config_support_segmenter_flag(monkeypatch):
    args = cli.parse_args(["--segmenter", "rvm"])
    assert args.segmenter == "rvm"
    cfg = AppConfig.from_args(args, env={})
    assert cfg.lighting.segmenter == "rvm"

    monkeypatch.delenv("KAMERA_SEGMENTER", raising=False)
    cli.apply_environment(args)
    assert AppConfig.from_env().lighting.segmenter == "rvm"
    assert main.parse_args(["--segmenter", "rvm"]).segmenter == "rvm"
