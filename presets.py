"""Sahne presetleri: ışık, bölge, görsel ve ses tercihlerini 1..5 yuvalarına JSON olarak kaydeder.

Bölge konumları kare boyutuna oranla saklanır; 720p'de kaydedilen sahne 1080p'de de doğru yere oturur.
Yalnızca config'e bağlıdır (OpenCV yüklemez); başlatıcı da list_presets ile kullanabilir.
"""

import json
import logging
import math
import os
import sys

import config
from logging_setup import configure_logging

logger = logging.getLogger(__name__)

VERSION = 1
# Çalışma klasöründen bağımsız: uygulamanın kendi klasöründe
PRESET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), config.PRESET_DIR)
SLOTS = range(1, config.PRESET_SLOTS + 1)

_MODE_NAMES = [mode.name for mode in config.MODES]
_WIN_F1 = 0x70  # Windows HighGUI: sanal tuş kodu << 16
_X11_F1 = 0xFFBE  # GTK/Qt: alt 16 bit tuş, üst bitler Shift, NumLock gibi değiştiriciler
_X11_SHIFT = 0x10000


# ---- Tuşlar ----

def decode_preset_key(key_ex, shift_down=False):
    """cv2.waitKeyEx kodunu (yuva, kaydet mi) ikilisine çevirir; F1..F5 değilse None."""
    if key_ex <= 0xFF:  # ASCII tuşlar ve "tuş yok" (-1)
        return None
    low = key_ex & 0xFFFF
    if low:
        slot = low - _X11_F1 + 1
        shift_down = shift_down or bool(key_ex & _X11_SHIFT)
    else:
        slot = (key_ex >> 16) - _WIN_F1 + 1
    return (slot, bool(shift_down)) if slot in SLOTS else None


def shift_pressed():
    """Shift şu an basılı mı? OpenCV Windows'ta bildirmediği için sistemden okunur; diğerlerinde False."""
    if sys.platform != "win32":
        return False
    import ctypes
    return bool(ctypes.windll.user32.GetAsyncKeyState(0x10) & 0x8000)


# ---- Sahne <-> veri ----

def capture_scene(control, frame_size, particle_theme, audio_on, audio_style):
    """Şu anki sahneyi JSON'a yazılabilir sözlüğe çevirir."""
    width, height = frame_size
    return {
        "mode_name": config.MODES[control.mode_index].name,
        "lights_off": bool(control.lights_off),
        "dimmer": float(control.dimmer),
        "custom_rgb": _rgb_list(control.custom_rgb),
        "regions": [{
            "id": region.id,
            "bbox_norm": [float(value) / side for value, side in
                          zip(region.bbox, (width, height, width, height))],
            "shape": region.shape,
            "mode_name": region.mode.name,
            "custom_rgb": _rgb_list(region.custom_rgb),
            "brightness": float(region.brightness),
            "enabled": bool(region.enabled),
        } for region in control.regions],
        "bokeh": control.bokeh,
        "back_aura": control.back_aura,
        "split_rim": bool(control.split_rim),
        "particle_theme": particle_theme,
        "audio_on": bool(audio_on),
        "audio_style": audio_style,
    }


def scene_regions(scene, frame_size):
    """load_preset sonucundaki bölgeleri verilen kare boyutunda RegionState listesine çevirir."""
    width, height = frame_size
    regions = []
    for item in scene["regions"]:
        x1, y1, x2, y2 = (min(round(value * side), side - 1) for value, side in
                          zip(item["bbox_norm"], (width, height, width, height)))
        if x2 > x1 and y2 > y1:
            regions.append(config.RegionState(
                id=item["id"], bbox=(x1, y1, x2, y2), mode=mode_named(item["mode_name"]),
                custom_rgb=item["custom_rgb"], brightness=item["brightness"],
                enabled=item["enabled"], shape=item["shape"]))
    return regions


def mode_named(name):
    return config.MODES[_MODE_NAMES.index(name)]


# ---- Dosya ----

def preset_path(slot, directory=None):
    if slot not in SLOTS:
        raise ValueError(f"Preset yuvası 1-{config.PRESET_SLOTS} olmalı: {slot}")
    return os.path.join(directory or PRESET_DIR, f"slot_{slot}.json")


def save_preset(slot, data, directory=None):
    """Sahneyi yuvaya atomik yazar ve dosya yolunu döndürür; yazılamazsa OSError, eski dosya korunur."""
    path = preset_path(slot, directory)
    data = {**data, "version": VERSION, "name": data.get("name") or f"Preset {slot}"}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    return path


def load_preset(slot, directory=None):
    """Yuvadaki sahne; boş, bozuk ya da desteklenmeyen sürümse None (bozuksa uyarı yazar).

    Eksik veya geçersiz alanlar güvenli varsayılana çevrilir.
    """
    path = preset_path(slot, directory)
    try:
        return _read(slot, path)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as error:
        configure_logging()
        logger.warning("UYARI: preset %s okunamadı: %s", slot, error)
        return None


def list_presets(directory=None):
    """Her yuva için {"slot", "filled", "name"}; boş veya okunamayan yuvada filled False, name None."""
    result = []
    for slot in SLOTS:
        try:
            name = _read(slot, preset_path(slot, directory))["name"]
        except (OSError, ValueError, RecursionError):
            name = None
        result.append({"slot": slot, "filled": name is not None, "name": name})
    return result


def _read(slot, path):
    with open(path, encoding="utf-8") as file:
        raw = json.load(file)  # bozuk JSON ve bozuk UTF-8 de ValueError'dır
    if not isinstance(raw, dict):
        raise ValueError("içerik bir sahne değil")
    if raw.get("version") != VERSION:
        raise ValueError(f"desteklenmeyen sürüm: {raw.get('version')!r}")
    name = raw.get("name")
    return {
        "name": name if isinstance(name, str) and name.strip() else f"Preset {slot}",
        "mode_name": _choice(raw.get("mode_name"), _MODE_NAMES),
        "lights_off": _flag(raw.get("lights_off"), False),
        "dimmer": _level(raw.get("dimmer")),
        "custom_rgb": _rgb(raw.get("custom_rgb")),
        "regions": _clean_regions(raw.get("regions")),
        "bokeh": _choice(raw.get("bokeh"), config.BACKGROUND_BLUR),
        "back_aura": _choice(raw.get("back_aura"), config.BACK_AURA_MODES),
        "split_rim": _flag(raw.get("split_rim"), True),
        "particle_theme": _choice(raw.get("particle_theme"), config.PARTICLE_THEMES),
        "audio_on": _flag(raw.get("audio_on"), False),
        "audio_style": _choice(raw.get("audio_style"), config.AUDIO_STYLES),
    }


def _clean_regions(items):
    """Yeri okunamayan bölgeleri atlar; geçersiz ya da yinelenen numaraya boştaki en küçüğü verir."""
    regions, used = [], set()
    for item in items if isinstance(items, list) else ():
        box = item.get("bbox_norm") if isinstance(item, dict) else None
        if not isinstance(box, list) or len(box) != 4 or not all(map(_is_number, box)):
            continue
        box = [min(max(float(value), 0.0), 1.0) for value in box]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        number = item.get("id")
        if type(number) is not int or number < 1 or number in used:
            number = next(n for n in range(1, len(used) + 2) if n not in used)
        used.add(number)
        regions.append({
            "id": number,
            "bbox_norm": box,
            "shape": _choice(item.get("shape"), ("rect", "ellipse")),
            "mode_name": _choice(item.get("mode_name"), _MODE_NAMES),
            "custom_rgb": _rgb(item.get("custom_rgb")),
            "brightness": _level(item.get("brightness")),
            "enabled": _flag(item.get("enabled"), True),
        })
    return regions


def _is_number(value):
    if type(value) is int:
        return abs(value) < 1e9  # float'a çevrilemeyen dev sayılar da elenir
    return type(value) is float and math.isfinite(value)


def _choice(value, options):
    """Seçeneklerden biri değilse ilk seçenek (varsayılan)."""
    options = list(options)
    return value if value in options else options[0]


def _flag(value, default):
    return value if isinstance(value, bool) else default


def _level(value):
    return min(max(float(value), config.DIMMER_MIN), 1.0) if _is_number(value) else 1.0


def _rgb(value):
    if not isinstance(value, list) or len(value) != 3 or not all(map(_is_number, value)):
        return None
    return tuple(min(max(int(channel), 0), 255) for channel in value)


def _rgb_list(rgb):
    return None if rgb is None else [int(channel) for channel in rgb]
