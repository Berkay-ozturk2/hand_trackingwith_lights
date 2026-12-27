"""Enjekte edilebilir, değişmez ve çözünürlüğe göre ölçeklenebilir uygulama yapılandırması (AppConfig)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

import config


def _read_int(env: Mapping[str, str], name: str, default: int, minimum: int) -> int:
    try:
        value = int(env.get(name, ""))
    except ValueError:
        return default
    return value if value >= minimum else default


@dataclass(frozen=True)
class CameraConfig:
    """Kamera, çözünürlük, ayna ve sanal kamera ayarları."""

    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    detect_width: int = 960
    mirror: bool = True
    virtual_cam_enabled: bool = False
    virtual_cam_fps: int = 30
    virtual_cam_mirror: bool = False
    vision_backend: str = config.VISION_BACKEND

    @property
    def ui_scale(self) -> float:
        return self.frame_height / 720.0

    @property
    def frame_size(self) -> tuple[int, int]:
        return (self.frame_width, self.frame_height)


@dataclass(frozen=True)
class GestureConfig:
    """MediaPipe el algılama, 1€ filtre ve hareket durum makinesi eşikleri."""

    min_detection_confidence: float = config.MIN_DETECTION_CONFIDENCE
    min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE
    max_num_hands: int = config.MAX_NUM_HANDS
    orb_max_hands: int = config.ORB_MAX_HANDS
    model_complexity: int = config.HAND_MODEL_COMPLEXITY
    debounce_window_seconds: float = config.DEBOUNCE_WINDOW_SECONDS
    debounce_min_share: float = config.DEBOUNCE_MIN_SHARE
    debounce_min_samples: int = config.DEBOUNCE_MIN_SAMPLES
    cooldown_seconds: float = config.COOLDOWN_SECONDS
    auto_lock_seconds: float = config.AUTO_LOCK_SECONDS
    start_locked: bool = config.START_LOCKED
    one_euro_min_cutoff: float = config.ONE_EURO_MIN_CUTOFF
    one_euro_beta: float = config.ONE_EURO_BETA
    one_euro_d_cutoff: float = config.ONE_EURO_D_CUTOFF


@dataclass(frozen=True)
class LightingConfig:
    """Sanal ışık motoru, maske ve düşük ışık parametreleri."""

    mask_scale: int = config.MASK_SCALE
    segmentation_async: bool = config.SEGMENTATION_ASYNC
    segmentation_interval: int = config.SEGMENTATION_INTERVAL
    auto_low_light: bool = config.AUTO_LOW_LIGHT
    low_light_on: float = config.LOW_LIGHT_ON
    low_light_off: float = config.LOW_LIGHT_OFF
    spot_radius_720p: float = 200.0
    rim_strength: float = config.RIM_STRENGTH
    sharpen_strength: float = config.SHARPEN_STRENGTH
    segmenter: str = config.SEGMENTER_BACKEND


@dataclass(frozen=True)
class AudioConfig:
    """Ses analizi, AGC ve Spectral Flux vuruş algılama parametreleri."""

    source: str = "SYS"
    blocksize: int = config.AUDIO_BLOCKSIZE
    noise_floor: float = config.AUDIO_NOISE_FLOOR
    agc_seconds: float = config.AUDIO_AGC_SECONDS
    beat_ratio: float = config.AUDIO_BEAT_RATIO
    beat_cooldown: float = config.AUDIO_BEAT_COOLDOWN
    beat_min: float = config.AUDIO_BEAT_MIN
    beat_history: float = config.AUDIO_BEAT_HISTORY
    spectrum_bands: int = config.AUDIO_SPECTRUM_BANDS


@dataclass(frozen=True)
class AppConfig:
    """Tüm alt sistemlere enjekte edilebilen, çözünürlükten bağımsız kök yapılandırma."""

    camera: CameraConfig = CameraConfig()
    gestures: GestureConfig = GestureConfig()
    lighting: LightingConfig = LightingConfig()
    audio: AudioConfig = AudioConfig()

    @property
    def ui_scale(self) -> float:
        return self.camera.ui_scale

    @property
    def frame_size(self) -> tuple[int, int]:
        return self.camera.frame_size

    def px(self, value_720p: float) -> float:
        """720p bazlı piksel değerini etkin çözünürlüğe ölçekler."""
        return value_720p * self.ui_scale

    def scaled(self, width: int, height: int) -> AppConfig:
        """Aynı ayarlarla yeni bir çözünürlük kopyası üretir (global config'i değiştirmez)."""
        cam = CameraConfig(
            camera_index=self.camera.camera_index,
            frame_width=max(int(width), 320),
            frame_height=max(int(height), 180),
            detect_width=self.camera.detect_width,
            mirror=self.camera.mirror,
            virtual_cam_enabled=self.camera.virtual_cam_enabled,
            virtual_cam_fps=self.camera.virtual_cam_fps,
            virtual_cam_mirror=self.camera.virtual_cam_mirror,
            vision_backend=self.camera.vision_backend,
        )
        return AppConfig(camera=cam, gestures=self.gestures, lighting=self.lighting, audio=self.audio)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AppConfig:
        """Ortam değişkenlerinden (KAMERA_*) yalıtılmış bir AppConfig oluşturur."""
        source_env = os.environ if env is None else env
        raw_backend = source_env.get("KAMERA_VISION_BACKEND", config.VISION_BACKEND).lower()
        vision_backend = raw_backend if raw_backend in config.VISION_BACKENDS else "legacy"
        cam = CameraConfig(
            camera_index=_read_int(source_env, "KAMERA_CAMERA_INDEX", config.CAMERA_INDEX, 0),
            frame_width=_read_int(source_env, "KAMERA_WIDTH", config.FRAME_WIDTH, 320),
            frame_height=_read_int(source_env, "KAMERA_HEIGHT", config.FRAME_HEIGHT, 180),
            detect_width=config.DETECT_WIDTH,
            mirror=config.MIRROR,
            virtual_cam_enabled=config.VIRTUAL_CAM_ENABLED,
            virtual_cam_fps=config.VIRTUAL_CAM_FPS,
            virtual_cam_mirror=config.VIRTUAL_CAM_MIRROR,
            vision_backend=vision_backend,
        )
        raw_seg = source_env.get("KAMERA_SEGMENTER", config.SEGMENTER_BACKEND).lower()
        segmenter = raw_seg if raw_seg in config.SEGMENTER_BACKENDS else "auto"
        raw_audio = source_env.get("KAMERA_AUDIO_SOURCE", config.AUDIO_SOURCE).upper()
        audio_source = raw_audio if raw_audio in ("SYS", "MIC") else "SYS"
        return cls(
            camera=cam,
            gestures=GestureConfig(),
            lighting=LightingConfig(segmenter=segmenter),
            audio=AudioConfig(source=audio_source),
        )

    @classmethod
    def from_args(cls, args, env: Mapping[str, str] | None = None) -> AppConfig:
        """CLI argümanlarını (cli.parse_args) ortam varsayılanlarının üzerine uygular."""
        base = cls.from_env(env)
        width, height = base.camera.frame_width, base.camera.frame_height
        res = getattr(args, "resolution", None)
        if res == "1080p":
            width, height = 1920, 1080
        elif res == "720p":
            width, height = 1280, 720
        cam_idx = getattr(args, "camera", None)
        audio_src = getattr(args, "audio_source", None) or base.audio.source
        cam = CameraConfig(
            camera_index=base.camera.camera_index if cam_idx is None else int(cam_idx),
            frame_width=width,
            frame_height=height,
            detect_width=base.camera.detect_width,
            mirror=base.camera.mirror,
            virtual_cam_enabled=bool(
                getattr(args, "virtual_cam", False)
                or getattr(args, "headless", False)
                or base.camera.virtual_cam_enabled
            ),
            virtual_cam_fps=base.camera.virtual_cam_fps,
            virtual_cam_mirror=base.camera.virtual_cam_mirror,
            vision_backend=getattr(args, "vision_backend", None) or base.camera.vision_backend,
        )
        seg_arg = getattr(args, "segmenter", None) or base.lighting.segmenter
        lighting = LightingConfig(
            mask_scale=base.lighting.mask_scale,
            segmentation_async=base.lighting.segmentation_async,
            segmentation_interval=base.lighting.segmentation_interval,
            auto_low_light=base.lighting.auto_low_light,
            low_light_on=base.lighting.low_light_on,
            low_light_off=base.lighting.low_light_off,
            spot_radius_720p=base.lighting.spot_radius_720p,
            rim_strength=base.lighting.rim_strength,
            sharpen_strength=base.lighting.sharpen_strength,
            segmenter=str(seg_arg).lower(),
        )
        return cls(
            camera=cam,
            gestures=base.gestures,
            lighting=lighting,
            audio=AudioConfig(source=str(audio_src).upper()),
        )
