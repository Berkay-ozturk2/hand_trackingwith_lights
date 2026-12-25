"""Önizleme çizimleri: durum kapsülü, alt kısayol şeridi, yardım penceresi, bölge ve ilerleme göstergeleri, debug yazıları.

Yalnızca önizleme penceresine çizilir; sanal kameraya giden kare bunlardan önce gönderilir.
Kamera üstündeki yazılar yalnızca ASCII (cv2.putText sınırı); ayrı yardım penceresi Pillow ile çizilir.
"""

import unicodedata
from functools import lru_cache

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # yardım penceresi cv2.putText ile çizilir
    Image = ImageDraw = ImageFont = None

import colorwheel
import config
import regionbar
from detector import Gesture
from lighting import resolve_mode

SELECTED = (0, 255, 255)  # seçili bölge vurgusu
FONT = cv2.FONT_HERSHEY_SIMPLEX
ORB_HINT = ("Swipe: throw | Fist: grip | 5 fingers 0.8s: Portal | Victory: crystals | 5 wide: tornado"
            " | 3: lighting")
HINT = "Fist 2s:Lantern | 1 hold:Edit region | 2:Mode | Open:Spot | Pinch x2:Region | Open+1:Color | 3:Switch mode"
PANEL = (24, 24, 24)
PANEL_ALPHA = 0.65
LOCKED_DOT = (0, 90, 255)  # turuncu-kırmızı
ACTIVE_DOT = (80, 220, 80)
BAR_HEIGHT = 38  # alt kısayol şeridi, 720p pikseli
BAR_COLORS = {True: (90, 230, 255), False: (110, 110, 110), None: (175, 175, 175),
              "REC": (80, 80, 255)}  # açık, kapalı, komut, kayıt
BAR_LINE = (70, 70, 70)  # üst kenar ve grup ayırıcıları
# Yardım penceresi, Pillow renkleri (R, G, B)
HELP_BACK, HELP_TITLE, HELP_TEXT = (24, 25, 29), (255, 255, 255), (222, 224, 230)
HELP_ACCENT = (255, 205, 100)  # tuş adları, KEYS başlığı ve renksiz emoji fontunda emojiler
HELP_BADGE, HELP_LINE = (52, 56, 68), (78, 82, 94)


def px(value):
    """720p'ye göre yazılmış piksel ölçüsünü çıktı çözünürlüğüne ölçekler."""
    return max(1, round(value * config.UI_SCALE))


def put_text(frame, text, origin, size, color, thickness=1):
    cv2.putText(frame, text, origin, FONT, size * config.UI_SCALE, color, px(thickness),
                cv2.LINE_AA)


def text_width(text, size):
    return cv2.getTextSize(text, FONT, size * config.UI_SCALE, px(1))[0][0]


def fit_text(text, size, max_width):
    """Yazıyı max_width piksele sığdırır; sığmazsa sonunu "..." ile kırpar (hiç yer yoksa boş)."""
    if text_width(text, size) <= max_width:
        return text
    low, high = 0, len(text)  # sığan en uzun ön ek (0: "..." bile sığmayabilir)
    while low < high:
        middle = (low + high + 1) // 2
        if text_width(text[:middle].rstrip() + "...", size) <= max_width:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip() + "..." if low else ""


def draw_hud(frame, fps, control, vcam_on=False, audio_text=""):
    """Sol üstte yarı saydam durum kapsülü. Yazılar yalnızca ASCII (cv2.putText sınırı)."""
    orb_mode = control.orb_mode  # ORB_PASS'te aydınlatma kilidi geçerli değildir
    locked = control.locked and not orb_mode
    status, dot = ("LOCKED", LOCKED_DOT) if locked else ("ACTIVE", ACTIVE_DOT)
    status += (" | ORB PASS (PORTAL)" if "PORTAL" in control.orb_status else " | ORB PASS (TORNADO)" if "TORNADO" in control.orb_status else " | ORB PASS (CRYSTALS)" if "CRYSTALS" in control.orb_status else " | ORB PASS") if orb_mode else (" | LIGHTING (LANTERN)" if control.lantern else " | LIGHTING")
    region = control.selected
    custom = (region or control).custom_rgb is not None and not control.lights_off
    name = "RGB" if custom else resolve_mode(control, region).name
    level = round((region.brightness if region else control.dimmer) * 100)
    target = f"Reg #{region.id}" if region else "BG"  # mod, renk ve parlaklık tuşlarının hedefi
    title = f"{status}   {target} | {name} | {level}%"
    rate = f"{fps:.0f} FPS"
    regions = len(control.regions)
    badges = ((control.orb_status, control.orb_status.startswith("ORB PASS:")),
              (f"Regions: {regions}", regions > 0), ("VCAM: ON", vcam_on),
              (f"BOKEH: {control.bokeh}", control.bokeh != "OFF"),
              (control.back_aura, control.back_aura != "OFF"),
              (audio_text, bool(audio_text)))
    badge = "   ".join(text for text, shown in badges if shown)
    x, y, radius = px(16), px(16), px(14)
    max_width = max(frame.shape[1] - 2 * x, 2 * radius + 2)
    # Dar karede önce rozetler, sonra başlık kırpılır; yazılar kapsülün dışına çıkmaz.
    room = max_width - px(34) - px(16)
    rate = fit_text(rate, 0.45, room)
    rate_w = text_width(rate, 0.45)
    title = fit_text(title, 0.6, room - px(24) - rate_w)
    title_w = text_width(title, 0.6)
    badge = fit_text(badge, 0.4, room - title_w - px(24) - rate_w - px(16))
    badge_w = px(16) + text_width(badge, 0.4) if badge else 0
    width = px(34) + title_w + px(24) + rate_w + badge_w + px(16)
    height = px(38)
    hint = fit_text(ORB_HINT if orb_mode else HINT, 0.45, max_width - px(32))
    if not locked:
        width = max(width, text_width(hint, 0.45) + px(32))
        height = px(62)

    # Tüm rozetler açıkken ya da dar karede kapsül sağ kenardan taşmasın (dilim ve köşeler bozulmasın).
    width = max(min(width, max_width), 2 * radius + 2)
    height = max(min(height, frame.shape[0] - y), 2 * radius + 2)
    area = frame[y:y + height, x:x + width]
    panel = area.copy()
    cv2.rectangle(panel, (radius, 0), (width - radius - 1, height - 1), PANEL, -1)
    cv2.rectangle(panel, (0, radius), (width - 1, height - radius - 1), PANEL, -1)
    for center in ((radius, radius), (width - radius - 1, radius),
                   (radius, height - radius - 1), (width - radius - 1, height - radius - 1)):
        cv2.circle(panel, center, radius, PANEL, -1, cv2.LINE_AA)
    cv2.addWeighted(panel, PANEL_ALPHA, area, 1.0 - PANEL_ALPHA, 0.0, dst=area)

    cv2.circle(frame, (x + px(18), y + px(19)), px(6), dot, -1, cv2.LINE_AA)
    put_text(frame, title, (x + px(34), y + px(25)), 0.6, (240, 240, 240))
    rate_x = x + px(34) + title_w + px(24)
    put_text(frame, rate, (rate_x, y + px(25)), 0.45, (160, 160, 160))
    if badge:
        put_text(frame, badge, (rate_x + rate_w + px(16), y + px(25)), 0.4, (130, 150, 130))
    if not locked and height >= px(62):
        put_text(frame, hint, (x + px(16), y + px(50)), 0.45, (190, 190, 190))


def draw_framing(frame, rect, progress):
    """Seçilmekte olan bölge: kesikli kenar, dolum halkası. Yalnızca önizlemeye çizilir."""
    x1, y1, x2, y2 = rect
    color = (90, 220, 255)
    for x in range(x1, x2, px(24)):
        for y in (y1, y2):
            cv2.line(frame, (x, y), (min(x + px(12), x2), y), color, px(1), cv2.LINE_AA)
    for y in range(y1, y2, px(24)):
        for x in (x1, x2):
            cv2.line(frame, (x, y), (x, min(y + px(12), y2)), color, px(1), cv2.LINE_AA)
    length = min(px(28), (x2 - x1) // 2, (y2 - y1) // 2)
    for x, dx in ((x1, length), (x2, -length)):
        for y, dy in ((y1, length), (y2, -length)):
            cv2.line(frame, (x, y), (x + dx, y), color, px(3), cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + dy), color, px(3), cv2.LINE_AA)
    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    cv2.circle(frame, center, px(24), (70, 70, 70), px(3), cv2.LINE_AA)
    cv2.ellipse(frame, center, (px(24), px(24)), -90, 0, 360 * progress, color, px(4), cv2.LINE_AA)
    text_y = y1 - px(10) if y1 > px(30) else y2 + px(22)
    put_text(frame, f"Framing ROI... {round(progress * 100)}%", (x1, text_y), 0.55, color)


def _region_outline(frame, region, grow, color, thickness):
    """Bölgenin şekline göre dikdörtgen ya da elips çizgisi; grow piksel dışarıdan."""
    x1, y1, x2, y2 = region.bbox
    if region.shape == "ellipse":
        cv2.ellipse(frame, ((x1 + x2) // 2, (y1 + y2) // 2),
                    ((x2 - x1) // 2 + grow, (y2 - y1) // 2 + grow), 0, 0, 360, color, thickness, cv2.LINE_AA)
    else:
        cv2.rectangle(frame, (x1 - grow, y1 - grow), (x2 + grow, y2 + grow), color, thickness, cv2.LINE_AA)


MOVE_COLOR, RESIZE_COLOR = (255, 200, 60), (40, 140, 255)  # açık mavi, turuncu


def _center_mark(frame, bbox, resizing):
    """MOVE: dört yöne oklar (yer serbest). RESIZE: çember içinde artı (merkez kilitli)."""
    x, y = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
    reach = px(13 if resizing else 20)
    for tone, thickness in (((30, 30, 30), 5), (RESIZE_COLOR if resizing else MOVE_COLOR, 2)):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            tip = (x + dx * reach, y + dy * reach)
            if resizing:
                cv2.line(frame, (x, y), tip, tone, px(thickness), cv2.LINE_AA)
            else:
                cv2.arrowedLine(frame, (x, y), tip, tone, px(thickness), cv2.LINE_AA, tipLength=0.4)
        if resizing:
            cv2.circle(frame, (x, y), reach, tone, px(thickness), cv2.LINE_AA)


def edit_notice(control):
    """MOVE/RESIZE sürerken üst ortada duran yazı (ASCII); ikisi de kapalıysa boş."""
    if control.resizing_region_id is not None:
        return f"RESIZING #{control.resizing_region_id}: 2 HANDS"
    return "" if control.moving_region_id is None else f"MOVING #{control.moving_region_id}: 1 HAND"


def draw_regions(frame, regions, selected_idx, editing_id=None, moving_id=None, handles=True, resizing_id=None):
    """Bölge çerçeveleri; seçili olan vurgulu, düzenleme odağındaki parlak ve EDITING etiketli.

    moving_id, resizing_id: MOVE/RESIZE modundaki bölge; kendi renginde ve merkez işaretiyle çizilir.
    handles: seçili bölgede fareyle tutulan köşe noktaları ve kenar
    ortası çizgileri. Yalnızca önizlemeye çizilir.
    """
    for idx, region in enumerate(regions):
        x1, y1, x2, y2 = region.bbox
        chosen = idx == selected_idx
        editing = region.id == editing_id
        color = (255, 255, 255) if editing else SELECTED if chosen else (150, 200, 150)
        if not region.enabled:
            color = (200, 200, 200) if editing else (110, 110, 110)  # kapalı bölge: soluk gri
        moving, resizing = region.id == moving_id, region.id == resizing_id
        if moving or resizing:
            color = RESIZE_COLOR if resizing else MOVE_COLOR
            _region_outline(frame, region, px(3), (255, 255, 255), px(1))
        elif editing:
            _region_outline(frame, region, px(3), SELECTED, px(2))
        _region_outline(frame, region, 0, color, px(5 if editing else 3 if chosen else 1))
        if moving or resizing:
            _center_mark(frame, region.bbox, resizing)
        if handles and (editing or chosen) and not moving:  # taşırken boyut kilitli: tutamak yok
            for (across, down), (x, y) in regionbar.handles(region.bbox).items():
                if across and down:
                    cv2.circle(frame, (x, y), px(7), (40, 40, 40), -1, cv2.LINE_AA)
                    cv2.circle(frame, (x, y), px(5), SELECTED, -1, cv2.LINE_AA)
                    continue
                reach_x, reach_y = (0, px(12)) if across else (px(12), 0)  # kenar boyunca uzanan kapsül
                for tone, thickness in (((40, 40, 40), 11), (SELECTED, 6)):
                    cv2.line(frame, (x - reach_x, y - reach_y), (x + reach_x, y + reach_y), tone,
                             px(thickness), cv2.LINE_AA)
        label = (f"#{region.id} EDITING" if editing
                 else f"#{region.id} [SELECTED]" if chosen else f"#{region.id}")
        if not region.enabled:
            label = f"#{region.id} OFF"
        if moving or resizing:
            label = f"#{region.id} {'RESIZING' if resizing else 'MOVING'}"
        for tone, thickness in (((0, 0, 0), 3), (color, 1)):  # koyu gölge: parlak zeminde okunur
            put_text(frame, label, (x1 + px(8), y1 + px(20)), 0.5, tone, thickness)


def draw_hover(frame, point, progress, leaving=False):
    """İşaret ucunda bölge odağı dolum halkası; leaving: boşlukta, arka plana geçiş. Yalnızca önizleme."""
    center = (int(point[0]), int(point[1]))
    size = (px(16), px(16))
    color = (90, 140, 255) if leaving else SELECTED
    cv2.circle(frame, center, px(16), (70, 70, 70), px(3), cv2.LINE_AA)
    cv2.ellipse(frame, center, size, -90, 0, 360 * progress, color, px(3), cv2.LINE_AA)
    if leaving:
        put_text(frame, "BACKGROUND", (center[0] + px(24), center[1] + px(5)), 0.45, color)


def draw_region_toolbar(frame, control):
    """Düzenleme odağındaki bölgenin çubuğu. Yalnızca önizlemeye çizilir (yayına/H moduna sızmaz)."""
    region = control.editing
    if region is None or not control.toolbar_rects:
        return
    regionbar.draw(frame, region, control.toolbar_rects, control.toolbar_hover,
                   control.toolbar_progress, control.toolbar_fired)


def draw_notice(frame, text):
    """Üst ortada kısa bildirim (UNDO gibi). Yalnızca önizlemeye çizilir."""
    width = text_width(text, 0.8)
    x = (frame.shape[1] - width) // 2
    for tone, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        put_text(frame, text, (x, px(60)), 0.8, tone, thickness)


def draw_hold(frame, point, progress, label, color=(90, 220, 255)):
    """OK, çift zafer ve CLEAR ALL komutlarının tutma halkası. Yalnızca önizlemeye çizilir."""
    center = (int(point[0]), int(point[1]))
    cv2.circle(frame, center, px(26), (70, 70, 70), px(4), cv2.LINE_AA)
    cv2.ellipse(frame, center, (px(26), px(26)), -90, 0, 360 * progress, color, px(4), cv2.LINE_AA)
    width = text_width(label, 0.55)
    for tone, thickness in (((0, 0, 0), 3), (color, 1)):
        put_text(frame, label, (center[0] - width // 2, center[1] + px(52)), 0.55, tone, thickness)


def draw_orb_speed(frame, hand, threshold):
    """Debug (D): topu tutan elin yanında anlık hız (px/s); eşik aşılınca yeşil, top fırlar."""
    speed = (hand.velocity[0] ** 2 + hand.velocity[1] ** 2) ** 0.5
    color = (90, 235, 90) if speed >= threshold else (235, 235, 235)
    x, y = hand.center
    origin = (int(x) + px(34), int(y) - px(34))
    put_text(frame, f"{speed:.0f} px/s", origin, 0.5, color, 1)
    put_text(frame, f"throw >= {threshold:.0f}", (origin[0], origin[1] + px(18)), 0.4, (170, 170, 170))


def draw_color_wheel(frame, control):
    """Yarı saydam renk tekeri, hedef halkası ve RGB değeri. Yalnızca önizlemeye çizilir."""
    radius = config.WHEEL_RADIUS
    cx, cy = (int(round(v)) for v in control.wheel_center)
    wheel, mask = colorwheel.wheel_image(radius)
    height, width = frame.shape[:2]
    left, top = max(cx - radius, 0), max(cy - radius, 0)
    right, bottom = min(cx + radius + 1, width), min(cy + radius + 1, height)
    if right <= left or bottom <= top:
        return
    part = (slice(top - cy + radius, bottom - cy + radius),
            slice(left - cx + radius, right - cx + radius))
    area = frame[top:bottom, left:right]
    blended = cv2.addWeighted(wheel[part], config.WHEEL_ALPHA, area, 1.0 - config.WHEEL_ALPHA, 0.0)
    cv2.copyTo(blended, mask[part], area)
    cv2.circle(frame, (cx, cy), radius, (235, 235, 235), px(1), cv2.LINE_AA)

    rgb = (control.selected or control).custom_rgb
    if rgb is None or control.wheel_pick is None:
        return
    dx, dy = control.wheel_pick
    target = (cx + int(round(dx)), cy + int(round(dy)))
    cv2.circle(frame, target, px(9), (0, 0, 0), px(3), cv2.LINE_AA)
    cv2.circle(frame, target, px(9), (255, 255, 255), px(1), cv2.LINE_AA)
    text = "RGB({}, {}, {})".format(*rgb)
    label_w = text_width(text, 0.55)
    x = min(max(cx - (label_w + px(22)) // 2, px(6)), width - label_w - px(30))
    y = cy + radius + px(26) if cy + radius + px(36) < height else cy - radius - px(14)
    cv2.rectangle(frame, (x - px(6), y - px(18)), (x + label_w + px(28), y + px(8)), PANEL, -1)
    cv2.rectangle(frame, (x, y - px(12)), (x + px(14), y + px(2)), rgb[::-1], -1)
    put_text(frame, text, (x + px(22), y), 0.55, (240, 240, 240))


POSE_LABELS = {
    Gesture.TOGETHER: "TOGETHER", Gesture.DIMMER: "INDEX", Gesture.FIST: "FIST",
    Gesture.OPEN: "OPEN", Gesture.SHAKA: "SHAKA", Gesture.VICTORY: "VICTORY",
    Gesture.OK_SIGN: "OK_SIGN", Gesture.THREE: "THREE",
}


def pose_name(hand):
    """Elin anlık pozunun adı (etiket ve debug için); FIVE_SPLAYED ve PINCH poz değil durum bayrağıdır."""
    if hand.is_ok_sign:
        return "OK_SIGN"  # OK halkası da kıskaç sayılır; daha özel olan yazılır
    if hand.is_pinching:
        return "PINCH"
    if hand.is_five_splayed:
        return "FIVE_SPLAYED"
    return POSE_LABELS.get(hand.pose, "-")


def draw_pose_label(frame, hand):
    """Bileğin yanına elin anlık pozu, büyük ve okunaklı. Açık ellerde parmak aralığı da yazılır."""
    label = pose_name(hand)
    if label in ("TOGETHER", "OPEN"):
        label += f" {hand.finger_gap:.2f}"
    scale = config.POSE_LABEL_SCALE
    height, width = frame.shape[:2]
    wrist_x, wrist_y = (int(v) for v in hand.points[0])
    x = min(max(wrist_x + px(14), px(4)), width - text_width(label, scale) - px(4))
    y = min(max(wrist_y + px(10), px(24)), height - px(8))
    for tone, thickness in (((0, 0, 0), 4), ((255, 255, 255), 2)):
        put_text(frame, label, (x, y), scale, tone, thickness)


def _debug_lines(hand):
    """Eşik göstergesi satırları: (yazı, eşiği geçti mi). Değerler config eşikleriyle kıyaslanır."""
    speed = (hand.velocity[0] ** 2 + hand.velocity[1] ** 2) ** 0.5
    names = ("idx", "mid", "rng", "pnk")
    lines = [(f"hand {hand.hand_id if hand.hand_id is not None else '-'} {hand.handedness or '?'}"
              f"  {pose_name(hand)}", True)]
    for name, value in zip(names, hand.reach):
        lines.append((f"{name} reach {value:5.2f}  open>{config.FINGER_OPEN_MARGIN:.2f}"
                      f" close<{config.FINGER_CLOSE_MARGIN:.2f}", value > config.FINGER_OPEN_MARGIN))
    lines.append((f"thumb splay {hand.thumb_splay:4.2f}  5-open>{config.FIVE_THUMB_SPLAY_MIN:.2f}",
                  hand.thumb_splay > config.FIVE_THUMB_SPLAY_MIN))
    lines.append((f"pinch {hand.pinch_ratio:4.2f}  ok<{config.OK_SIGN_MAX_PINCH:.2f}"
                  f"  pinch<{config.PINCH_SELECT_THRESHOLD:.2f}", hand.pinch_ratio < config.OK_SIGN_MAX_PINCH))
    lines.append((f"speed {speed:5.0f} px/s  throw>{config.ORB_THROW_SPEED_THRESHOLD:.0f}",
                  speed >= config.ORB_THROW_SPEED_THRESHOLD))
    return lines


def draw_debug_block(frame, hand):
    """Debug (D): sağ alt köşede ilk elin canlı eşik değerleri; eşiği geçenler yeşil."""
    lines = _debug_lines(hand)
    scale, gap = 0.45, px(18)
    width = max(text_width(text, scale) for text, _ in lines) + px(20)
    height = gap * len(lines) + px(14)
    frame_h, frame_w = frame.shape[:2]
    x, y = frame_w - width - px(12), frame_h - height - px(12)
    area = frame[y:y + height, x:x + width]
    cv2.addWeighted(area, 0.35, np.zeros_like(area), 0.65, 0.0, area)
    for index, (text, passed) in enumerate(lines):
        color = (120, 235, 120) if passed else (210, 210, 210)
        put_text(frame, text, (x + px(10), y + px(18) + index * gap), scale, color)


# Yardım içeriği. Hareketler: satır başına (emoji, ASCII açıklama) girdileri. Emojiler tek kod noktasıdır:
# Pillow, birleşik olanları (3️⃣ gibi) boş kutuyla çizer.
_ORB_GESTURES = (
    (("✋", "Open palm 0.3s: orb appears in hand"),),
    (("💨", "Swipe fast toward other hand: throw"),),
    (("👐", "Other hand open near orb: catch"),),
    (("✊", "Fist: grip orb (hold it)"),),
    (("🖐", "5 fingers wide 0.8s: PORTAL form"),),
    (("✊", "Fist 0.25s in portal: back to orb"),),
    (("✌", "VICTORY 0.35s while holding: CRYSTAL SWARM"),),
    (("👋", "Swarm: move hand to steer, swipe to fling"),),
    (("✊", "FIST 0.35s in swarm: gather back to orb"),),
    (("🌀", "FIVE wide 0.35s in swarm: CRYSTAL TORNADO"),),
    (("✌", "VICTORY 0.35s in tornado: fling out"),),
    (("✊", "FIST 0.35s in tornado: gather to orb"),),
    (("💎", "C in swarm/tornado: prism theme"),),
    (("🤏", "Pinch both hands 0.35s: PLASMA ARC"), ("✊", "FIST 0.35s: arc off"),),
    (("🤟", "THREE fingers 0.75s: switch to LIGHTING"),),
)
_ORB_KEYS = (
    "C: orb color   L: grip toggle   X: clear orb + arc + paint",
    "Q: plasma arc between two hands",
    "M: audio light   A: style   S: source SYS/MIC",
    "E: back aura OFF/AURA/SPECTRUM/WAVE (behind you)",
    "F: background blur OFF/SOFT/STRONG   G: two-color rim light",
    "F1-F5: load scene preset   Shift+F1-F5: save scene",
    "T: switch mode   V: virtual cam   B: record hands",
    "D: debug/skeleton   H: hide HUD   K/?: help   ESC: quit",
)
_LIGHT_GESTURES = (
    (("✋", "Open palm: spot light follows hand"),),
    (("☝", "INDEX hold 0.6s on region: edit (power/shape/move/resize/X)"),),
    (("👋", "MOVE button: 1 hand moves, size stays"),),
    (("👐", "RESIZE button: 2 hands set width/height, center stays"),),
    (("✊", "MOVE/RESIZE done: hold still 0.6s or FIST"),),
    (("🤏", "Pinch x2 (two hands): draw a region"),),
    (("🎨", "Open + INDEX: color wheel"), ("☝", "INDEX + thumb: dimmer"),),
    (("✌", "VICTORY 0.35s: next mode"), ("✌", "VICTORY x2: sync"),),
    (("👌", "OK 0.7s: delete region"), ("🤙", "SHAKA: lock"),),
    (("✏", "Light paint (W): INDEX draws, other pose lifts pen"),),
    (("🔦", "FIST 2s: lantern"), ("🦋", "Butterfly (2 hands): particles"),),
    (("🤟", "THREE fingers 0.75s: switch to ORB PASS"),),
)
_LIGHT_KEYS = (
    "MOUSE on region: drag to move, corner/side handle to resize",
    "SHIFT+corner: keep ratio   CLICK on empty area: background",
    "WHEEL on region: resize   SHIFT+WHEEL: width   CTRL+WHEEL: height",
    "ARROWS: move region   SHIFT+ARROWS: width/height",
    "0: background   1-9: region   Tab: next target",
    "Z: delete region   R: clear all   U: undo",
    "M: audio light   A: style   S: source SYS/MIC",
    "E: back aura OFF/AURA/SPECTRUM/WAVE (behind you)",
    "F: background blur OFF/SOFT/STRONG   G: two-color rim light",
    "P: particles BUTTERFLY/FIREFLY/EMBERS/SNOW",
    "Q: plasma arc between two hands",
    "W: light paint OFF/FADE/HOLD   X: clear   U: undo stroke",
    "N: next light mode   +/-: brightness   O: lights off",
    "F1-F5: load scene preset   Shift+F1-F5: save scene",
    "L: lock   T: switch mode   V: virtual cam",
    "B: record hands   D: debug   H: hide HUD   K/?: help   ESC: quit",
    "ENTER/ESC while moving/resizing a region: place it",
)


def help_lines(orb_mode):
    """Yardımın ASCII satırları: yalnızca aktif modun el hareketleri ve klavye kısayolları."""
    title, gestures, keys = (("ORB PASS - HAND GESTURES", _ORB_GESTURES, _ORB_KEYS) if orb_mode else
                             ("LIGHTING - HAND GESTURES", _LIGHT_GESTURES, _LIGHT_KEYS))
    return title, ["   ".join(text for _, text in row) for row in gestures], "KEYS", list(keys)


def help_entries(orb_mode):
    """Yardım penceresinin girdileri: hareket satırları (emoji, açıklama), tuş satırları (tuş, açıklama)."""
    title, _, keys_title, keys = help_lines(orb_mode)
    key_rows = []
    for line in keys:
        row = []
        for part in line.split("   "):
            head, text = part.split(": ", 1)
            key, _, rest = head.partition(" ")  # "MOUSE on region: ...": tuş yalnızca MOUSE
            row.append((key, f"{rest}: {text}" if rest else text))
        key_rows.append(tuple(row))
    return title, _ORB_GESTURES if orb_mode else _LIGHT_GESTURES, keys_title, tuple(key_rows)


def shortcut_items(control, audio_on=False, vcam_on=False, recording=False, debug_on=False,
                   help_on=False, particles="BUTTERFLY", arc_on=False, has_paint=False):
    """Alt şeridin grupları; her grup (yazı, durum) listesidir.

    Durum: True açık, False kapalı, None tek seferlik komut, "REC" kayıt sürüyor.
    B, D, Q ve W yalnızca açıkken, çizim X'i yalnızca çizgi varken, P yalnızca kelebek dışı temada görünür; U ve ESC yalnızca yardım panelindedir.
    """
    bokeh, aura = control.bokeh, control.back_aura
    effects = [("F:Bokeh" if bokeh == "OFF" else f"F:{bokeh.capitalize()}", bokeh != "OFF"),
               ({"SPECTRUM": "E:Spec", "WAVE": "E:Wave"}.get(aura, "E:Aura"), aura != "OFF"),
               ("G:Rim", control.split_rim), ("M:Audio", audio_on)]
    if audio_on:  # yalnızca ses açıkken çalışan tuşlar
        effects += [("A:Style", None), ("S:Source", None)]
    if arc_on:
        effects.append(("Q:Arc", True))
    system = [("V:VCam", vcam_on), ("H:HUD", None), ("K:Help", help_on)]
    if recording:
        system.append(("B:Rec", "REC"))
    if debug_on:
        system.append(("D:Debug", True))
    if control.orb_mode:
        return [[("C:Color", None), ("L:Grip", None), ("X:Clear", None)], effects,
                [("T:Light", None)] + system]
    groups = [[("N:Mode", None), ("+/-:Dim", None), ("O:Off", control.lights_off)], effects]
    if particles != "BUTTERFLY":
        effects.append((f"P:{particles.capitalize()}", True))
    if control.painting:
        effects.append((f"W:{control.paint_mode.capitalize()}", True))
        if has_paint:
            effects.append(("X:Clear", None))
    if control.regions:
        groups.append([("Tab/0-9:Reg", None), ("Z:Del", None), ("R:Clear", None)])
    lock = ("L:Locked" if control.locked else "L:Lock", control.locked)
    return groups + [[("T:Orb", None), lock] + system]


@lru_cache(maxsize=16)
def _bar_layout(groups, width):
    """Etiket gruplarını şeride yerleştirir: (yazı boyu, [(x, satır)], [(ayırıcı x, satır)], satır sayısı).

    Önce tek satır denenir ve yazı biraz küçültülür; yine sığmazsa grup sınırından iki satıra bölünür.
    """
    def spaces(size):  # etiketler arası ve gruplar arası boşluk
        return round(px(18) * size / 0.45), round(px(34) * size / 0.45)

    def row_width(row, size):
        gap, group_gap = spaces(size)
        return (sum(text_width(t, size) for group in row for t in group)
                + gap * sum(len(group) - 1 for group in row) + group_gap * (len(row) - 1))

    room = width - 2 * px(10)
    size, rows = 0.45, [groups]
    while size > 0.38 and row_width(groups, size) > room:
        size = round(size - 0.01, 2)
    if row_width(groups, size) > room:
        # Satırların en genişi en dar olacak grup sınırından bölünür.
        split = min(range(1, len(groups)), key=lambda i: max(row_width(groups[:i], 0.4),
                                                             row_width(groups[i:], 0.4)))
        size, rows = 0.40, [groups[:split], groups[split:]]
        while size > 0.05 and max(row_width(row, size) for row in rows) > room:
            size -= 0.01
    gap, group_gap = spaces(size)
    spots, dividers = [], []
    for index, row in enumerate(rows):
        x = (width - row_width(row, size)) // 2
        for number, group in enumerate(row):
            if number:
                dividers.append((x - gap + group_gap // 2, index))
                x += group_gap - gap
            for text in group:
                spots.append((x, index))
                x += text_width(text, size) + gap
    return size, spots, dividers, len(rows)


def append_shortcut_bar(frame, groups):
    """Karenin ALTINA kısayol şeridi eklenmiş yeni bir kare döndürür; kamera pikselleri değişmez.

    Yalnızca önizleme penceresi içindir, sanal kameraya gönderilmez. groups: shortcut_items().
    """
    frame_h, width = frame.shape[:2]
    bar = px(BAR_HEIGHT)
    output = cv2.copyMakeBorder(frame, 0, bar, 0, 0, cv2.BORDER_CONSTANT, value=PANEL)
    output[frame_h] = BAR_LINE
    size, spots, dividers, rows = _bar_layout(
        tuple(tuple(text for text, _ in group) for group in groups), width)
    ascent = cv2.getTextSize("H", FONT, size * config.UI_SCALE, px(1))[0][1]
    for x, row in dividers:
        middle = frame_h + round(bar * (row + 0.5) / rows)
        cv2.line(output, (x, middle - ascent), (x, middle + ascent), BAR_LINE, px(1))
    items = [item for group in groups for item in group]
    for (text, state), (x, row) in zip(items, spots):
        baseline = frame_h + round(bar * (row + 0.5) / rows + 0.5 * ascent)
        put_text(output, text, (x, baseline), size, BAR_COLORS[state])
    return output


@lru_cache(maxsize=256)
def _help_font(name, size):
    """Windows yazı tipi; sistemde yoksa None."""
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return None


def _help_fonts(size):
    """(normal, kalın, başlık, emoji) yazı tipleri; Pillow veya biri yoksa None."""
    if ImageFont is None:
        return None
    fonts = (_help_font("segoeui.ttf", size), _help_font("segoeuib.ttf", size),
             _help_font("segoeuib.ttf", size * 1.2), _help_font("seguiemj.ttf", size * 1.3))
    return None if None in fonts else fonts


def _help_layout(entries, size, s, fonts):
    """s yazı boyunda yerleşim: [(tür, işaret, yazı, x, satır ortası, işaret genişliği)]; sığmazsa None.

    Bir satırın girdileri yan yana dizilir, sığmayan alt satıra geçer.
    """
    regular, bold, header, _ = fonts
    title, gestures, keys_title, keys = entries
    margin, step = 1.1 * s, 1.75 * s
    right = size[0] - margin
    items, y = [], 0.8 * s
    for kind, heading, rows in (("emoji", title, gestures), ("key", keys_title, keys)):
        if margin + header.getlength(heading) > right:
            return None
        items.append(("title", heading, "", margin, y + 0.8 * s, 0))
        y += 2.2 * s
        for row in rows:
            x = margin
            for mark, text in row:
                lead = 1.7 * s if kind == "emoji" else bold.getlength(mark) + 0.9 * s
                span = lead + 0.5 * s + regular.getlength(text)
                if x > margin and x + span > right:
                    x, y = margin, y + step
                if x + span > right:
                    return None
                items.append((kind, mark, text, x, y + step / 2, lead))
                x += span + 1.5 * s
            y += step
        y += 0.4 * s
    return items if y + 0.3 * s <= size[1] else None


def _render_help_text(orb_mode, size):
    """Yardımı pencerenin piksel boyutunda, sığan en büyük yazıyla çizer; Pillow/yazı tipi yoksa None."""
    if _help_fonts(12) is None:
        return None
    entries = help_entries(orb_mode)
    image = Image.new("RGB", size, HELP_BACK)
    items = None
    for half in range(52, 7, -1):  # 26'dan 4 piksele yarımşar iner
        s = half / 2
        fonts = _help_fonts(s)
        items = _help_layout(entries, size, s, fonts)
        if items:
            break
    if items:  # yoksa pencere yazı sığmayacak kadar küçük
        regular, bold, header, emoji = fonts
        draw = ImageDraw.Draw(image)
        for kind, mark, text, x, middle, lead in items:
            x, base = round(x), round(middle + 0.36 * s)  # tam piksel: harfler net kalır
            if kind == "title":
                draw.text((x, base), mark, HELP_TITLE if mark == entries[0] else HELP_ACCENT, header, "ls")
                line = round(middle + 0.95 * s)
                draw.line((x, line, size[0] - 1 - x, line), HELP_LINE)
                continue
            if kind == "key":
                draw.rounded_rectangle((x, round(middle - 0.75 * s), round(x + lead), round(middle + 0.75 * s)),
                                       0.4 * s, HELP_BADGE)
                draw.text((x + round(0.45 * s), base), mark, HELP_ACCENT, bold, "ls")
            else:
                left, top, right, bottom = emoji.getbbox(mark, anchor="ls")
                draw.text((round(x + (lead - left - right) / 2), round(middle - (top + bottom) / 2)), mark,
                          HELP_ACCENT, emoji, "ls", embedded_color=True)
            draw.text((round(x + lead + 0.5 * s), base), text, HELP_TEXT, regular, "ls")
    return np.asarray(image)[:, :, ::-1].copy()


def render_help_window(orb_mode, size=(520, 560)):
    """Ayrı yardım penceresinin (genişlik, yükseklik) boyutundaki BGR görüntüsü.

    Yazı ve satır aralığı pencereye göre birlikte ölçeklenir; hiçbir satır taşmaz. Pillow veya Segoe UI
    yoksa cv2.putText ile emojisiz çizilir.
    """
    width, height = size
    drawn = _render_help_text(orb_mode, (width, height))
    if drawn is not None:
        return drawn
    image = np.full((height, width, 3), PANEL, dtype=np.uint8)
    title, gestures, keys_title, keys = help_lines(orb_mode)
    # (yazı, boy, renk, satır yüksekliği)
    rows = [(title, 0.62, (255, 255, 255), 40)] + [(t, 0.48, (235, 235, 235), 24) for t in gestures]
    rows += [(keys_title, 0.55, (120, 220, 255), 42)] + [(t, 0.46, (205, 205, 205), 24) for t in keys]
    margin = 18
    k = min(1.6, width / px(2 * margin + 1), height / px(sum(row[3] for row in rows) + margin))
    while k > 0.02 and any(text_width(text, s * k) > width - 2 * px(margin) * k for text, s, _, _ in rows):
        k *= 0.98
    if k <= 0.02:
        return image  # yazı sığmayacak kadar küçük pencere
    x, y = round(px(margin) * k), 0.0
    for text, text_size, color, step in rows:
        y += px(step) * k
        put_text(image, text, (x, round(y - px(6) * k)), text_size * k, color)
        if text in (title, keys_title):
            line = round(y + px(3) * k)
            cv2.line(image, (x, line), (width - 1 - x, line), BAR_LINE, 1)
            y += px(4) * k
    return image


def draw_help(frame, orb_mode):
    """Kare üstü yardım; uygulama artık ayrı pencereyi (render_help_window) kullanır. Sağ kenara yaslı, yarı saydam yardım paneli; orta ve sol alan (kişi) boş kalır. Yalnızca önizlemeye çizilir; sanal kameraya gönderilen kare bundan önce kopyalanır."""
    title, gestures, keys_title, keys = help_lines(orb_mode)
    rows = [(title, 0.65, (255, 255, 255))] + [(t, 0.5, (235, 235, 235)) for t in gestures]
    rows += [(keys_title, 0.55, (120, 220, 255))] + [(t, 0.45, (200, 200, 200)) for t in keys]
    frame_h, frame_w = frame.shape[:2]
    max_w, max_h = int(frame_w * config.HELP_MAX_WIDTH) - px(8), frame_h - 2 * px(8)
    width = max(text_width(t, size) for t, size, _ in rows) + px(40)
    height = px(26) * len(rows) + px(24)
    # Panel ayrılan alana sığmıyorsa yazı, satır aralığı ve boşluklar birlikte küçülür.
    k = min(1.0, max_w / width, max_h / height)
    gap = int(px(26) * k)
    if gap < 1:
        return
    pad, top = int(px(20) * k), int(px(28) * k)
    width, height = min(int(width * k), max_w), min(gap * len(rows) + int(px(24) * k), max_h)
    x = frame_w - px(8) - width
    # Yer varsa durum kapsülünün (px(16) + px(62)) altından başlar.
    y = min(max((frame_h - height) // 2, px(86)), frame_h - px(8) - height)
    area = frame[y:y + height, x:x + width]
    cv2.addWeighted(area, 1.0 - config.HELP_ALPHA, np.zeros_like(area), config.HELP_ALPHA, 0.0, area)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (120, 120, 120), 1, cv2.LINE_AA)
    for index, (text, size, color) in enumerate(rows):
        put_text(frame, fit_text(text, size * k, width - 2 * pad),
                 (x + pad, y + top + index * gap), size * k, color)


def audio_hud_text(audio, mapper):
    """HUD rozeti: ses tepkili mod açıkken stil veya mikrofon uyarısı."""
    status = audio.status
    if status == "nomic":
        return "NO MIC"
    if status == "off":
        return ""
    return f"AUDIO {audio.source}: {mapper.style_name}" if status == "ok" else f"AUDIO {audio.source} ..."


def to_ascii(text):
    """Türkçe ve aksanlı harfleri ASCII karşılığına çevirir (cv2.putText sınırı); gerisi "?" olur."""
    parts = unicodedata.normalize("NFKD", text.replace("ı", "i"))
    return "".join(c for c in parts if not unicodedata.combining(c)).encode("ascii", "replace").decode()


def draw_audio_debug(frame, audio):
    """Debug (D): aktif ses aygıtı adı ve ham RMS, ses dalgası kutusunun üstünde tek satırda."""
    head, tail = f"audio {audio.source}: ", f"  RMS {audio.rms:.4f}"
    if audio.note:
        tail += "  (fallback MIC)"
    room = frame.shape[1] - 2 * px(16) - text_width(head + tail, 0.45)
    name = fit_text(to_ascii(audio.device_name or "-")[:40], 0.45, room)  # dar karede ad kısalır
    y = frame.shape[0] - round(config.AUDIO_WAVE_MARGIN + config.AUDIO_WAVE_SIZE[1]) - px(8)
    put_text(frame, head + name + tail, (px(16), y), 0.45, (120, 235, 120))


def draw_audio_meter(frame, state):
    """Sol altta Level/Bass/Mid/Treble çubukları. Uygulama artık effects.AudioWaveVisualizer kullanır;
    bu işlev yalnızca dış çağrılar için durur."""
    height = frame.shape[0]
    bar_w, bar_h, gap = px(14), px(60), px(8)
    x0, y0 = px(16), height - px(16) - bar_h - px(16)
    values = (state.level, state.bass, state.mid, state.treble)
    names = ("L", "B", "M", "T")
    for i, (value, name) in enumerate(zip(values, names)):
        x = x0 + i * (bar_w + gap)
        cv2.rectangle(frame, (x, y0), (x + bar_w, y0 + bar_h), (70, 70, 70), 1)
        top = y0 + bar_h - int(bar_h * min(max(value, 0.0), 1.0))
        cv2.rectangle(frame, (x + 1, top), (x + bar_w - 1, y0 + bar_h - 1),
                      (80, 80, 255) if state.beat and i == 1 else (120, 235, 120), -1)
        put_text(frame, name, (x + px(2), y0 + bar_h + px(14)), 0.4, (200, 200, 200))


def draw_rec(frame, seconds_left):
    """Kayıt göstergesi (yalnızca önizleme): kırmızı nokta ve kalan süre."""
    height, width = frame.shape[:2]
    label = f"REC {seconds_left:4.1f}s"
    x = width - text_width(label, 0.6) - px(36)
    cv2.circle(frame, (x - px(14), px(28)), px(7), (40, 40, 255), -1, cv2.LINE_AA)
    put_text(frame, label, (x, px(34)), 0.6, (240, 240, 255), 2)
