"""Komut satırı. main.py bunu config'ten önce okur: çözünürlük bütün ölçekli sabitleri belirler.

Bu yüzden yalnızca standart kütüphaneyi kullanır; config veya OpenCV içe aktarmaz.
"""

import argparse
import os

RESOLUTIONS = {"720p": (1280, 720), "1080p": (1920, 1080)}


def _camera_index(text):
    index = int(text)
    if index < 0:
        raise argparse.ArgumentTypeError("0 veya daha buyuk olmali")
    return index


def parse_args(argv=None):
    """Verilmeyen --camera, --resolution ve --audio-source None kalır: config'teki değer geçerlidir."""
    parser = argparse.ArgumentParser(prog="main.py", description="El hareketiyle sanal ortam isigi")
    parser.add_argument("--virtual-cam", action="store_true",
                        help="acilista sanal kamera yayinini baslat")
    parser.add_argument("--orb", action="store_true",
                        help="Isik Paslasma modu acik basla (T tusu ile de acilir)")
    parser.add_argument("--headless", action="store_true",
                        help="onizleme penceresi acma (sanal kamera otomatik acilir)")
    parser.add_argument("--preset", type=int, choices=range(1, 6), metavar="1-5",
                        help="acilista bu yuvadaki sahne presetini yukle")
    parser.add_argument("--camera", type=_camera_index, metavar="N", help="kamera indeksi (0, 1, 2...)")
    parser.add_argument("--resolution", choices=tuple(RESOLUTIONS), help="cikti cozunurlugu")
    parser.add_argument("--audio-source", type=str.upper, choices=("SYS", "MIC"),
                        help="ses kaynagi: sistem sesi veya mikrofon")
    parser.add_argument("--audio", action="store_true", help="ses tepkili isigi acilista ac")
    parser.add_argument("--vision-backend", type=str.lower, choices=("legacy", "tasks"),
                        help="MediaPipe arka ucu: legacy (mp.solutions) veya tasks (HandLandmarker/ImageSegmenter)")
    parser.add_argument("--segmenter", type=str.lower, choices=("auto", "mediapipe", "rvm"),
                        help="kisi segmentasyonu: auto, mediapipe veya rvm (Robust Video Matting ONNX)")
    parser.add_argument("--log-level", type=str.upper, choices=("DEBUG", "INFO", "WARNING", "ERROR"),
                        default="INFO", help="gunluk ayrinti seviyesi (varsayilan INFO)")
    return parser.parse_args(argv)


def apply_environment(args):
    """Seçimleri config'in okuduğu ortam değişkenlerine yazar; config içe aktarılmadan çağrılır."""
    if args.camera is not None:
        os.environ["KAMERA_CAMERA_INDEX"] = str(args.camera)
    if args.resolution:
        width, height = RESOLUTIONS[args.resolution]
        os.environ["KAMERA_WIDTH"], os.environ["KAMERA_HEIGHT"] = str(width), str(height)
    if args.audio_source:
        os.environ["KAMERA_AUDIO_SOURCE"] = args.audio_source
    if getattr(args, "vision_backend", None):
        os.environ["KAMERA_VISION_BACKEND"] = args.vision_backend
    if getattr(args, "segmenter", None):
        os.environ["KAMERA_SEGMENTER"] = args.segmenter
