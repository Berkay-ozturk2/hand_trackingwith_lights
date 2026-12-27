"""MediaPipe Tasks modellerini atomik (.tmp -> rename) olarak models/ klasörüne indirir.

Kullanım:
    python download_models.py
    python download_models.py --force
"""

from __future__ import annotations

import argparse
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path

from logging_setup import configure_logging

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

HAND_MODEL_FILENAME = "hand_landmarker.task"
SEGMENTER_MODEL_FILENAME = "selfie_segmenter_landscape.tflite"
RVM_MODEL_FILENAME = "rvm_mobilenetv3_fp32.onnx"

MODEL_SPECS: dict[str, str] = {
    HAND_MODEL_FILENAME: (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
    SEGMENTER_MODEL_FILENAME: (
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_segmenter_landscape/float16/latest/"
        "selfie_segmenter_landscape.tflite"
    ),
}

OPTIONAL_MODEL_SPECS: dict[str, str] = {
    RVM_MODEL_FILENAME: (
        "https://github.com/PeterL1n/RobustVideoMatting/releases/download/"
        "v1.0.0/rvm_mobilenetv3_fp32.onnx"
    ),
}

_CHUNK_BYTES = 64 * 1024
_TIMEOUT_SECONDS = 30.0


def download_file(url: str, target: Path, *, force: bool = False, opener=urllib.request.urlopen) -> Path:
    """Tek bir modeli atomik olarak (.tmp -> os.replace) indirir.

    İndirme yarıda kesilirse geçici .tmp dosyası temizlenir ve bozuk hedef bırakılmaz.
    """
    target = Path(target)
    if target.exists() and target.stat().st_size > 0 and not force:
        logger.info("Model zaten mevcut: %s (%d bayt)", target, target.stat().st_size)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    try:
        logger.info("İndiriliyor: %s -> %s", url, target.name)
        with opener(url, timeout=_TIMEOUT_SECONDS) as response, tmp.open("wb") as out:
            written = 0
            while True:
                chunk = response.read(_CHUNK_BYTES)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
        if written == 0:
            raise OSError(f"Boş yanıt alındı: {url}")
        os.replace(tmp, target)
        logger.info("Tamamlandı: %s (%.1f KB)", target, written / 1024.0)
        return target
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def download_all(
    models_dir: Path = MODELS_DIR,
    *,
    force: bool = False,
    include_rvm: bool = False,
    opener=urllib.request.urlopen,
) -> dict[str, Path]:
    """MediaPipe Tasks modellerini (ve istenirse RVM ONNX modelini) hedef klasöre indirir."""
    specs = dict(MODEL_SPECS)
    if include_rvm:
        specs.update(OPTIONAL_MODEL_SPECS)
    results: dict[str, Path] = {}
    for filename, url in specs.items():
        results[filename] = download_file(url, Path(models_dir) / filename, force=force, opener=opener)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="download_models.py",
        description="MediaPipe Tasks (.task / .tflite) ve opsiyonel RVM (.onnx) modellerini indirir.",
    )
    parser.add_argument("--dir", type=Path, default=MODELS_DIR, help="hedef klasör (varsayılan: models/)")
    parser.add_argument("--force", action="store_true", help="mevcut modelleri yeniden indir")
    parser.add_argument("--rvm", action="store_true", help="Robust Video Matting (ONNX) studio modelini de indir")
    parser.add_argument("--log-level", type=str.upper, choices=("DEBUG", "INFO", "WARNING", "ERROR"),
                        default="INFO", help="günlük seviyesi")
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    try:
        download_all(args.dir, force=args.force, include_rvm=args.rvm)
    except (OSError, urllib.error.URLError) as error:
        logger.error("Model indirilemedi: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
