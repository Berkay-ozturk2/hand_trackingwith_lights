"""Bölge düğmeleri: güç (aç/kapa) ve X (sil); yerleşim, isabet testi ve çizim (yalnızca önizleme)."""
import cv2

import config


def buttons():
    """Soldan sağa düğme tanımları: [(tür, değer, etiket)]."""
    return [("toggle", None, "POWER"), ("close", None, "X")]


def layout(bbox, frame_size):
    """İki düğmenin dikdörtgenleri: bölgenin sağ üst köşesine hizalı, kare içine kaydırılmış."""
    width, height = frame_size
    size, gap = round(config.REGION_WIDGET_SIZE), round(config.REGION_WIDGET_GAP)
    inset = round(config.REGION_WIDGET_INSET)
    total = 2 * size + gap
    x1, y1, x2, y2 = bbox
    left = min(max(x2 - inset - total, 0), max(width - total, 0))
    top = min(max(y1 + inset, 0), max(height - size, 0))
    return [(left + i * (size + gap), top, left + i * (size + gap) + size, top + size)
            for i in range(2)]


def hit(rects, x, y):
    """(x, y) noktasının düştüğü düğmenin sırası (parmak payıyla); yoksa None."""
    margin = config.REGION_WIDGET_HIT_MARGIN
    for idx, (x1, y1, x2, y2) in enumerate(rects):
        if x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin:
            return idx
    return None


def draw(frame, region, rects, hover_idx, hover_progress, fired_idx):
    """Güç ve X düğmelerini, parmağın üstündeki düğmenin dolum halkasıyla çizer.

    fired_idx: az önce tetiklenen düğme; kısa süre sarı dış çerçeveyle vurgulanır.
    """
    thick = max(2, round(2 * config.UI_SCALE))
    for idx, (x1, y1, x2, y2) in enumerate(rects):
        active = idx == hover_idx
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        if idx == 0:
            on = region.enabled
            fill = (40, 150, 70) if on else (60, 60, 60)
            ring = (90, 230, 120) if on else (130, 130, 130)
            glyph = (255, 255, 255) if on else (170, 170, 170)
        else:
            fill, ring, glyph = (30, 30, 150), (190, 190, 190), (255, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255) if active else ring, 2, cv2.LINE_AA)
        pad = (x2 - x1) // 4
        if idx == 0:  # güç ikonu: üstü açık daire + dikey çizgi
            r = (x2 - x1) // 4 + 1
            cv2.ellipse(frame, center, (r, r), 0, -50, 230, glyph, thick, cv2.LINE_AA)
            cv2.line(frame, (center[0], center[1] - r - 2), (center[0], center[1] - 1), glyph, thick,
                     cv2.LINE_AA)
        else:
            cv2.line(frame, (x1 + pad, y1 + pad), (x2 - pad, y2 - pad), glyph, thick, cv2.LINE_AA)
            cv2.line(frame, (x2 - pad, y1 + pad), (x1 + pad, y2 - pad), glyph, thick, cv2.LINE_AA)
        if idx == fired_idx:
            cv2.rectangle(frame, (x1 - thick, y1 - thick), (x2 + thick, y2 + thick), (0, 255, 255),
                          thick, cv2.LINE_AA)
        if idx == hover_idx and hover_progress > 0:
            radius = (x2 - x1) // 2 + 4
            cv2.ellipse(frame, center, (radius, radius), -90, 0, 360 * hover_progress,
                        (0, 255, 255) if idx == 0 else (0, 0, 255), 4, cv2.LINE_AA)
