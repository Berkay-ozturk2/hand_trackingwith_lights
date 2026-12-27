"""Saf bölge, çubuk ve renk tekeri geometrisi (UI/OpenCV bağımlılığı yoktur)."""

from __future__ import annotations

import colorsys
import math
from typing import Any

import config

BBox = tuple[int, int, int, int]
FrameSize = tuple[int, int]


def buttons() -> list[tuple[str, None, str]]:
    """Soldan sağa düğme tanımları: [(tür, değer, etiket)]."""
    return [
        ("toggle", None, "POWER"),
        ("shape", None, "SHAPE"),
        ("move", None, "MOVE"),
        ("resize", None, "RESIZE"),
        ("close", None, "X"),
    ]


def handles(bbox: BBox) -> dict[tuple[int, int], tuple[int, int]]:
    """Fare tutamakları: {(yatay, dikey): nokta}, önce dört köşe, sonra dört kenar ortası.

    Yön -1 sol/üst, 1 sağ/alt kenarın kaydığını, 0 o eksenin değişmediğini söyler.
    """
    x1, y1, x2, y2 = bbox
    xs, ys = {-1: x1, 0: (x1 + x2) // 2, 1: x2}, {-1: y1, 0: (y1 + y2) // 2, 1: y2}
    corners = ((-1, -1), (1, -1), (-1, 1), (1, 1))
    sides = ((-1, 0), (1, 0), (0, -1), (0, 1))
    return {(across, down): (xs[across], ys[down]) for across, down in corners + sides}


def layout(bbox: BBox, frame_size: FrameSize) -> list[BBox]:
    """Düğmelerin dikdörtgenleri: kutunun dışında, sağ kenarına hizalı ve kare içinde.

    Sırasıyla üstü, altı ve yanları denenir. Hiçbirinde yer yoksa (kareyi kaplayan bölge) kutunun içinde,
    alt ortada durur: numara etiketi ve köşe tutamakları orada da açık kalır.
    """
    width, height = frame_size
    count, gap = len(buttons()), round(config.REGION_WIDGET_GAP)
    size = min(round(config.REGION_WIDGET_SIZE), (width - (count - 1) * gap) // count, height)
    offset, ceiling = round(config.REGION_WIDGET_OFFSET), round(config.REGION_WIDGET_TOP)
    total = count * size + (count - 1) * gap
    x1, y1, x2, y2 = bbox
    above, below = y1 - offset - size, y2 + offset
    left, side = x2 - total, max(y1, ceiling)
    if above >= ceiling:
        top = above
    elif below + size <= height:
        top = below
    elif above >= 0:  # durum kapsülünün altına girebilir ama kutuyu örtmez
        top = above
    elif x2 + offset + total <= width:
        left, top = x2 + offset, side
    elif x1 - offset - total >= 0:
        left, top = x1 - offset - total, side
    else:
        left, top = (x1 + x2 - total) // 2, y2 - offset - size
    left = min(max(left, 0), max(width - total, 0))
    top = min(max(top, 0), max(height - size, 0))
    return [
        (left + i * (size + gap), top, left + i * (size + gap) + size, top + size)
        for i in range(count)
    ]


def hit(rects: list[BBox] | tuple[BBox, ...], x: float, y: float) -> int | None:
    """(x, y) noktasının düştüğü düğmenin sırası (parmak payıyla); yoksa None."""
    margin = config.REGION_WIDGET_HIT_MARGIN
    for idx, (x1, y1, x2, y2) in enumerate(rects):
        if x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin:
            return idx
    return None


def pick_wheel_color(dx: float, dy: float, radius: float | None = None) -> tuple[int, int, int] | None:
    """Merkeze göre (dx, dy) noktasının (R, G, B) rengi; tekerlek dışında None."""
    if radius is None:
        radius = config.WHEEL_RADIUS
    distance = math.hypot(dx, dy)
    if distance > radius:
        return None
    hue = math.atan2(-dy, dx) / (2 * math.pi) % 1.0
    low = config.WHEEL_MIN_SATURATION
    saturation = low + (1.0 - low) * distance / radius
    return tuple(round(value * 255) for value in colorsys.hsv_to_rgb(hue, saturation, 1.0))


def contains(region: Any, x: float, y: float, margin: float = 0) -> bool:
    """Nokta bölgenin (şekline göre, margin piksel paylı) içinde mi?"""
    x1, y1, x2, y2 = region.bbox
    if region.shape == "ellipse":
        across = (x - (x1 + x2) / 2) / ((x2 - x1) / 2 + margin)
        down = (y - (y1 + y2) / 2) / ((y2 - y1) / 2 + margin)
        return across * across + down * down <= 1.0
    return x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin


def shift_inside(bbox: tuple[float, float, float, float], frame_size: FrameSize) -> tuple[float, float, float, float]:
    """bbox'ı boyutunu koruyarak kare içine kaydırır."""
    x1, y1, x2, y2 = bbox
    dx = max(-x1, 0) + min(frame_size[0] - 1 - x2, 0)
    dy = max(-y1, 0) + min(frame_size[1] - 1 - y2, 0)
    return x1 + dx, y1 + dy, x2 + dx, y2 + dy


def size_limits(bbox, frame_size):
    """Merkezi oynatmadan verilebilecek en küçük ve en büyük (genişlik, yükseklik)."""
    limits = []
    for start, end, side in zip(bbox[:2], bbox[2:], frame_size):
        low = min(config.ROI_MIN_SIZE_RATIO * side, end - start)  # yuvarlamayla azıcık küçük kalan büyümesin
        limits.append((low, min(start + end, 2 * (side - 1) - start - end)))  # yakın kenara kadar
    return zip(*limits)


def scaled_size(bbox, size, scale, frame_size):
    """size'ı (bbox'ın kesirli boyutu) oranını koruyarak ölçekler; bir kenar sınıra gelince durur."""
    low, high = size_limits(bbox, frame_size)
    scale = max(scale, *(limit / max(side, 1) for limit, side in zip(low, size)))
    scale = min(scale, *(limit / max(side, 1) for limit, side in zip(high, size)))
    return size[0] * scale, size[1] * scale


def resized(bbox: BBox, width: float, height: float, frame_size: FrameSize) -> BBox:
    """bbox'a merkezinden yeni genişlik ve yükseklik verir; iki eksen ayrı kırpılır.

    Merkez piksel piksel aynı kalır: kare kenarına dayanan kutu yana itilmez, büyümesi durur.
    """
    low, high = size_limits(bbox, frame_size)
    starts, ends = [], []
    for start, end, wanted, least, most in zip(bbox[:2], bbox[2:], (width, height), low, high):
        total = start + end  # merkezin iki katı
        starts.append(int(round((total - min(max(wanted, least), most)) / 2)))
        ends.append(total - starts[-1])
    return (*starts, *ends)
