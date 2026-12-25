"""Bölge düğmeleri: güç (aç/kapa), şekil, taşıma, boyut ve X (sil); yerleşim, isabet testi ve çizim (yalnızca önizleme).

Fareyle tutulan köşe ve kenar tutamaklarının yeri de buradadır."""
import cv2

import config


def buttons():
    """Soldan sağa düğme tanımları: [(tür, değer, etiket)]."""
    return [("toggle", None, "POWER"), ("shape", None, "SHAPE"), ("move", None, "MOVE"),
            ("resize", None, "RESIZE"), ("close", None, "X")]


def handles(bbox):
    """Fare tutamakları: {(yatay, dikey): nokta}, önce dört köşe, sonra dört kenar ortası.

    Yön -1 sol/üst, 1 sağ/alt kenarın kaydığını, 0 o eksenin değişmediğini söyler.
    """
    x1, y1, x2, y2 = bbox
    xs, ys = {-1: x1, 0: (x1 + x2) // 2, 1: x2}, {-1: y1, 0: (y1 + y2) // 2, 1: y2}
    corners = ((-1, -1), (1, -1), (-1, 1), (1, 1))
    sides = ((-1, 0), (1, 0), (0, -1), (0, 1))
    return {(across, down): (xs[across], ys[down]) for across, down in corners + sides}


def layout(bbox, frame_size):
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
    return [(left + i * (size + gap), top, left + i * (size + gap) + size, top + size)
            for i in range(count)]


def hit(rects, x, y):
    """(x, y) noktasının düştüğü düğmenin sırası (parmak payıyla); yoksa None."""
    margin = config.REGION_WIDGET_HIT_MARGIN
    for idx, (x1, y1, x2, y2) in enumerate(rects):
        if x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin:
            return idx
    return None


def draw(frame, region, rects, hover_idx, hover_progress, fired_idx):
    """Düğmeleri, parmağın üstündeki düğmenin dolum halkasıyla çizer.

    fired_idx: az önce tetiklenen düğme; kısa süre sarı dış çerçeveyle vurgulanır.
    """
    thick = max(2, round(2 * config.UI_SCALE))
    for idx, ((x1, y1, x2, y2), (kind, _, _)) in enumerate(zip(rects, buttons())):
        active = idx == hover_idx
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        if kind == "toggle":
            on = region.enabled
            fill = (40, 150, 70) if on else (60, 60, 60)
            ring = (90, 230, 120) if on else (130, 130, 130)
            glyph = (255, 255, 255) if on else (170, 170, 170)
        elif kind != "close":
            fill, ring, glyph = (110, 75, 35), (200, 170, 120), (255, 255, 255)
        else:
            fill, ring, glyph = (30, 30, 150), (190, 190, 190), (255, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255) if active else ring, 2, cv2.LINE_AA)
        pad = (x2 - x1) // 4
        if kind == "toggle":  # güç ikonu: üstü açık daire + dikey çizgi
            r = (x2 - x1) // 4 + 1
            cv2.ellipse(frame, center, (r, r), 0, -50, 230, glyph, thick, cv2.LINE_AA)
            cv2.line(frame, (center[0], center[1] - r - 2), (center[0], center[1] - 1), glyph, thick,
                     cv2.LINE_AA)
        elif kind == "shape":  # basınca geçilecek şekil
            if region.shape == "ellipse":
                cv2.rectangle(frame, (x1 + pad, y1 + pad), (x2 - pad, y2 - pad), glyph, thick, cv2.LINE_AA)
            else:
                cv2.circle(frame, center, pad + 1, glyph, thick, cv2.LINE_AA)
        elif kind == "move":  # dört yönlü ok
            reach = (x2 - x1) // 2 - pad // 2
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                tip = (center[0] + dx * reach, center[1] + dy * reach)
                cv2.arrowedLine(frame, center, tip, glyph, thick, cv2.LINE_AA, tipLength=0.4)
        elif kind == "resize":  # köşegen çift ok
            reach = (x2 - x1) // 2 - pad // 2 - thick
            for way in (1, -1):
                tip = (center[0] + way * reach, center[1] - way * reach)
                cv2.arrowedLine(frame, center, tip, glyph, thick, cv2.LINE_AA, tipLength=0.5)
        else:
            cv2.line(frame, (x1 + pad, y1 + pad), (x2 - pad, y2 - pad), glyph, thick, cv2.LINE_AA)
            cv2.line(frame, (x2 - pad, y1 + pad), (x1 + pad, y2 - pad), glyph, thick, cv2.LINE_AA)
        if idx == fired_idx:
            cv2.rectangle(frame, (x1 - thick, y1 - thick), (x2 + thick, y2 + thick), (0, 255, 255),
                          thick, cv2.LINE_AA)
        if idx == hover_idx and hover_progress > 0:
            radius = (x2 - x1) // 2 + 4
            cv2.ellipse(frame, center, (radius, radius), -90, 0, 360 * hover_progress,
                        (0, 0, 255) if kind == "close" else (0, 255, 255), 4, cv2.LINE_AA)
