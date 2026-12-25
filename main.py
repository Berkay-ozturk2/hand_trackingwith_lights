"""Kamera döngüsü. L: kilit, Tab/1-9: bölge seç, Z: seçili bölgeyi sil, R: tüm bölgeleri sil, V: sanal kamera, H: durum kapsülünü gizle, D: el iskeleti, poz etiketi ve eşik göstergesi, K/?: yardım paneli, B: landmark kaydı, ESC: çıkış."""

import argparse
import gc
import signal
import threading
import time

import cv2
import numpy as np

import colorwheel
import config
import regionbar
from detector import (AsyncPersonSegmenter, Gesture, GestureStateMachine, HandTracker,
                      LatestFrameWorker, PersonSegmenter)
from recorder import LandmarkRecorder
from audio import AudioReactiveAnalyzer
from effects import AudioLightMapper, ButterflyParticleSystem, LightOrbSystem, theme_color
from lighting import VirtualLightingEngine, resolve_mode
from virtual_cam import VirtualCamera

# Kare döngüsü çok küçük geçici nesne üretir; sık gen0 çöp toplama p95 kare süresini sıçratır.
gc.set_threshold(30000, 20, 20)

WINDOW = "Virtual Lighting"
ESC = 27
TAB = 9
SELECTED = (0, 255, 255)  # seçili bölge vurgusu

FONT = cv2.FONT_HERSHEY_SIMPLEX
ORB_HINT = ("Swipe: throw | Fist: grip | 5 fingers 0.8s: Portal | Victory: crystals | 5 wide: tornado"
            " | C: color | L: lock | X: clear | 3: lighting")
HINT = "Fist 2s:Lantern | 1 hold:Edit region | 2:Mode | Open:Spot | Pinch x2:Region | Open+1:Color | 3:Switch mode | U:Undo"
PANEL = (24, 24, 24)
PANEL_ALPHA = 0.65
LOCKED_DOT = (0, 90, 255)  # turuncu-kırmızı
ACTIVE_DOT = (80, 220, 80)
PREVIEW_SIZE = (1280, 720)  # açılıştaki pencere boyutu; büyütülürse tam çözünürlük görünür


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


def open_camera():
    camera = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    # MJPG olmadan birçok webcam 720p'de düşük FPS verir.
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, 30)
    # Eski kareler kuyrukta birikmesin.
    if not camera.set(cv2.CAP_PROP_BUFFERSIZE, 1):
        print("Not: kamera sürücüsü tampon boyutu ayarını desteklemiyor.")
    if camera.isOpened():
        code = int(camera.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((code >> shift) & 0xFF) for shift in (0, 8, 16, 24))
        print(f"Kamera ayarı: {int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
              f"{fourcc if fourcc.isalnum() else '?'} "
              f"(istenen {config.FRAME_WIDTH}x{config.FRAME_HEIGHT} MJPG)")
    return camera


def fit_frame(frame):
    """Kameranın karesini çıktı boyutuna getirir; en-boy oranını bozmadan ortadan kırpar."""
    target_w, target_h = config.FRAME_WIDTH, config.FRAME_HEIGHT
    height, width = frame.shape[:2]
    if (width, height) == (target_w, target_h):
        return frame
    if width * target_h > height * target_w:
        cropped = height * target_w // target_h
        left = (width - cropped) // 2
        frame = frame[:, left:left + cropped]
    else:
        cropped = width * target_h // target_w
        top = (height - cropped) // 2
        frame = frame[top:top + cropped]
    method = cv2.INTER_AREA if frame.shape[1] > target_w else cv2.INTER_LINEAR
    return cv2.resize(frame, (target_w, target_h), interpolation=method)


def report_frame_size(frame):
    height, width = frame.shape[:2]
    if (width, height) == (config.FRAME_WIDTH, config.FRAME_HEIGHT):
        print(f"Kameradan gelen kare: {width}x{height} (büyütme yok)")
    elif width < config.FRAME_WIDTH or height < config.FRAME_HEIGHT:
        print(f"UYARI: kamera {width}x{height} veriyor; çıktı {config.FRAME_WIDTH}x"
              f"{config.FRAME_HEIGHT} boyutuna büyütülüyor (upscale). Bu gerçek detay eklemez.")
    else:
        print(f"Kameradan gelen kare: {width}x{height}; {config.FRAME_WIDTH}x"
              f"{config.FRAME_HEIGHT} boyutuna küçültülüyor")


class FrameReader:
    """Kamerayı ayrı iş parçacığında okur ve her zaman en yeni kareyi verir.

    1080p'de JPEG çözme, büyütme ve ayna işlemi ışık işlemeyle aynı anda yürür.
    """

    TIMEOUT = 10.0  # bu süre kare gelmezse kamera kopmuş sayılır

    def __init__(self, camera):
        self._camera = camera
        self._ready = threading.Condition()
        self._frame = None
        self._ended = False
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def read(self):
        """Yeni kareyi bekleyip döndürür; kamera kareyi veremiyorsa None."""
        with self._ready:
            self._ready.wait_for(lambda: self._frame is not None or self._ended, self.TIMEOUT)
            frame, self._frame = self._frame, None
            return frame

    def close(self):
        self._closed = True
        self._thread.join(self.TIMEOUT)

    def _run(self):
        reported = False
        try:
            while not self._closed:
                ok, frame = self._camera.read()
                if not ok:
                    break
                if not reported:
                    reported = True
                    report_frame_size(frame)
                frame = fit_frame(frame)
                if config.MIRROR:
                    frame = cv2.flip(frame, 1)
                with self._ready:
                    self._frame = frame
                    self._ready.notify()
        finally:
            with self._ready:
                self._ended = True
                self._ready.notify()


class LowLightMeter:
    """Ortalama parlaklıktan 0 (aydınlık) .. 1 (karanlık) düşük ışık faktörü üretir.

    Parlaklık her LOW_LIGHT_CHECK_INTERVAL karede bir, kareden seyrek örneklenerek
    ölçülür (maliyeti ihmal edilebilir); faktör her karede EMA ile hedefe kayar.
    """

    _LUMA = (0.114, 0.587, 0.299)  # B, G, R

    def __init__(self):
        self.factor = 0.0
        self.mean_luma = 255.0
        self._target = 0.0
        self._frames = 0

    def update(self, frame):
        if not config.AUTO_LOW_LIGHT:
            return 0.0
        if self._frames % config.LOW_LIGHT_CHECK_INTERVAL == 0:
            # Her 16. piksel yeterli bir örnektir: 1280x720'de ~3600 piksel.
            means = cv2.mean(frame[::16, ::16])[:3]
            self.mean_luma = sum(w * m for w, m in zip(self._LUMA, means))
            t = (config.LOW_LIGHT_LUMA_THRESHOLD - self.mean_luma) / config.LOW_LIGHT_RANGE
            t = min(max(t, 0.0), 1.0)
            self._target = t * t * (3.0 - 2.0 * t)  # smoothstep
        self._frames += 1
        self.factor += config.EMA_LOW_LIGHT * (self._target - self.factor)
        if self.factor < 0.005 and self._target == 0.0:
            self.factor = 0.0
        return self.factor


def draw_hud(frame, fps, control, vcam_on=False, audio_text=""):
    """Sol üstte yarı saydam durum kapsülü. Yazılar yalnızca ASCII (cv2.putText sınırı)."""
    orb_mode = control.orb_mode  # ORB_PASS'te aydınlatma kilidi geçerli değildir
    locked = control.locked and not orb_mode
    status, dot = ("LOCKED", LOCKED_DOT) if locked else ("ACTIVE", ACTIVE_DOT)
    status += (" | ORB PASS (PORTAL)" if "PORTAL" in control.orb_status else " | ORB PASS (TORNADO)" if "TORNADO" in control.orb_status else " | ORB PASS (CRYSTALS)" if "CRYSTALS" in control.orb_status else " | ORB PASS") if orb_mode else (" | LIGHTING (LANTERN)" if control.lantern else " | LIGHTING")
    region = control.selected
    name = resolve_mode(control, region).name
    level = round((region.brightness if region else control.dimmer) * 100)
    if region:
        name = f"#{region.id} {name}"
    title = f"{status}   {name} | {level}%"
    rate = f"{fps:.0f} FPS"
    regions = len(control.regions)
    badges = ((control.orb_status, control.orb_status.startswith("ORB PASS:")),
              (f"Regions: {regions}", regions > 0), ("VCAM: ON", vcam_on),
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


def draw_regions(frame, regions, selected_idx, editing_id=None):
    """Bölge çerçeveleri; seçili olan vurgulu, düzenleme odağındaki parlak ve EDITING etiketli.

    Yalnızca önizlemeye çizilir.
    """
    for idx, region in enumerate(regions):
        x1, y1, x2, y2 = region.bbox
        chosen = idx == selected_idx
        editing = region.id == editing_id
        color = (255, 255, 255) if editing else SELECTED if chosen else (150, 200, 150)
        if not region.enabled:
            color = (200, 200, 200) if editing else (110, 110, 110)  # kapalı bölge: soluk gri
        if editing:
            cv2.rectangle(frame, (x1 - px(3), y1 - px(3)), (x2 + px(3), y2 + px(3)), SELECTED,
                          px(2), cv2.LINE_AA)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, px(5 if editing else 3 if chosen else 1),
                      cv2.LINE_AA)
        label = (f"#{region.id} EDITING" if editing
                 else f"#{region.id} [SELECTED]" if chosen else f"#{region.id}")
        if not region.enabled:
            label = f"#{region.id} OFF"
        for tone, thickness in (((0, 0, 0), 3), (color, 1)):  # koyu gölge: parlak zeminde okunur
            put_text(frame, label, (x1 + px(8), y1 + px(20)), 0.5, tone, thickness)


def draw_hover(frame, point, progress, leaving=False):
    """İşaret ucunda bölge odağı dolum halkası; leaving: boşlukta, odaktan çıkış. Yalnızca önizleme."""
    center = (int(point[0]), int(point[1]))
    size = (px(16), px(16))
    color = (90, 140, 255) if leaving else SELECTED
    cv2.circle(frame, center, px(16), (70, 70, 70), px(3), cv2.LINE_AA)
    cv2.ellipse(frame, center, size, -90, 0, 360 * progress, color, px(3), cv2.LINE_AA)
    if leaving:
        put_text(frame, "EXIT EDIT", (center[0] + px(24), center[1] + px(5)), 0.45, color)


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


def help_lines(orb_mode):
    """Yardım panelinin satırları: yalnızca aktif modun el hareketleri ve klavye kısayolları."""
    if orb_mode:
        return ("ORB PASS - HAND GESTURES", [
            "Open palm 0.3s: orb appears in hand",
            "Swipe fast toward other hand: throw",
            "Other hand open near orb: catch",
            "Fist: grip orb (hold it)",
            "5 fingers wide 0.8s: PORTAL form",
            "Fist 0.25s in portal: back to orb",
            "VICTORY 0.35s while holding: CRYSTAL SWARM",
            "Swarm: move hand to steer, swipe to fling",
            "FIST 0.35s in swarm: gather back to orb",
            "FIVE wide 0.35s in swarm: CRYSTAL TORNADO",
            "VICTORY 0.35s in tornado: fling out",
            "FIST 0.35s in tornado: gather to orb",
            "C in swarm/tornado: prism theme",
            "THREE fingers 0.75s: switch to LIGHTING",
        ], "KEYS", [
            "C: orb color   L: grip toggle   X: clear orb",
            "M: audio light   A: style   S: source SYS/MIC",
            "T: switch mode   V: virtual cam   B: record hands",
            "D: debug/skeleton   H: hide HUD   K/?: help   ESC: quit",
        ])
    return ("LIGHTING - HAND GESTURES", [
        "Open palm: spot light follows hand",
        "INDEX hold 0.6s on region: edit it (power / X buttons)",
        "Pinch x2 (two hands): draw a region",
        "Open + INDEX: color wheel   INDEX + thumb: dimmer",
        "VICTORY 0.35s: next mode   VICTORY x2: sync",
        "OK 0.7s: delete region   SHAKA: lock",
        "FIST 2s: lantern   Butterfly (2 hands): butterflies",
        "THREE fingers 0.75s: switch to ORB PASS",
    ], "KEYS", [
        "Tab/1-9: select region   Z: delete   R: clear all   U: undo",
        "M: audio light   A: style   S: source SYS/MIC",
        "O: lights off   L: lock   T: switch mode   V: virtual cam",
        "B: record hands   D: debug   H: hide HUD   K/?: help   ESC: quit",
    ])


def draw_help(frame, orb_mode):
    """Yarı saydam yardım paneli. Yalnızca önizlemeye çizilir; sanal kameraya gönderilen kare bundan önce kopyalanır."""
    title, gestures, keys_title, keys = help_lines(orb_mode)
    rows = [(title, 0.65, (255, 255, 255))] + [(t, 0.5, (235, 235, 235)) for t in gestures]
    rows += [(keys_title, 0.55, (120, 220, 255))] + [(t, 0.45, (200, 200, 200)) for t in keys]
    frame_h, frame_w = frame.shape[:2]
    max_w, max_h = frame_w - 2 * px(8), frame_h - 2 * px(8)
    width = max(text_width(t, size) for t, size, _ in rows) + px(40)
    height = px(26) * len(rows) + px(24)
    # Panel kareye sığmıyorsa yazı, satır aralığı ve boşluklar birlikte küçülür.
    k = min(1.0, max_w / width, max_h / height)
    gap = int(px(26) * k)
    if gap < 1:
        return
    pad, top = int(px(20) * k), int(px(28) * k)
    width, height = min(int(width * k), max_w), min(gap * len(rows) + int(px(24) * k), max_h)
    x, y = (frame_w - width) // 2, (frame_h - height) // 2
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


def draw_audio_debug(frame, audio):
    """Debug (D): aktif ses aygıtı adı ve ham RMS tek satırda (yalnızca önizleme)."""
    name = (audio.device_name or "-").encode("ascii", "replace").decode()
    text = f"audio {audio.source}: {name[:40]}  RMS {audio.rms:.4f}"
    if audio.note:
        text += "  (fallback MIC)"
    put_text(frame, text, (px(16), frame.shape[0] - px(100)), 0.45, (120, 235, 120))


def draw_audio_meter(frame, state):
    """Sol altta Level/Bass/Mid/Treble çubukları (yalnızca önizleme; sanal kameraya gitmez)."""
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


def set_orb_mode(orb, tracker, machine, enabled):
    """Işık Paslaşma modunu açar/kapatır: 4 el algılama ve hareket çakışmalarının bastırılması."""
    orb.set_enabled(enabled)
    tracker.wide = enabled
    machine.set_orb_mode(enabled)


def render_scene(engine, orb, butterflies, frame, control, hands, dt, person_mask=None,
                 low_light=0.0, audio_mod=None, audio_state=None):
    """Efekt fiziğini ilerletir, kareyi aydınlatır ve efektleri çizer; temiz (HUD'suz) kareyi döndürür.

    Top önce güncellenir: çevre ışığı ve topun kendisi aynı karede aynı konumdadır.
    """
    butterflies.update(dt, control)
    orb.update(dt, control, hands, (frame.shape[1], frame.shape[0]))
    control.orb_status = orb.status
    output = engine.apply(frame, control, person_mask, low_light, orb.light_source, audio_mod)
    butterflies.draw(output)
    orb.draw(output, audio_state)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="El hareketiyle sanal ortam isigi")
    parser.add_argument("--virtual-cam", action="store_true",
                        help="acilista sanal kamera yayinini baslat")
    parser.add_argument("--orb", action="store_true",
                        help="Isik Paslasma modu acik basla (T tusu ile de acilir)")
    parser.add_argument("--headless", action="store_true",
                        help="onizleme penceresi acma (sanal kamera otomatik acilir)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    headless = args.headless
    want_vcam = args.virtual_cam or headless or config.VIRTUAL_CAM_ENABLED

    camera = open_camera()
    if not camera.isOpened():
        camera.release()
        raise SystemExit(f"Camera {config.CAMERA_INDEX} could not be opened.")

    # Ctrl+C döngüyü kare sınırında durdurur; ikinci Ctrl+C zorla keser.
    stop = threading.Event()

    def request_stop(*_):
        stop.set()
        signal.signal(signal.SIGINT, signal.default_int_handler)

    previous_handler = signal.signal(signal.SIGINT, request_stop)

    tracker = HandTracker()
    segmenter = AsyncPersonSegmenter() if config.SEGMENTATION_ASYNC else PersonSegmenter()
    recorder = LandmarkRecorder()
    tracker.recorder = recorder
    show_help = False
    audio = AudioReactiveAnalyzer()
    audio_map = AudioLightMapper()
    audio_on = False
    audio_dt_mark = time.perf_counter()
    engine = VirtualLightingEngine()
    machine = GestureStateMachine()
    vcam = VirtualCamera()
    detection = LatestFrameWorker(tracker.process)
    hands = []
    show_skeleton = True
    show_hud = True
    fps = 0.0
    was_locked = None
    region_count = 0
    window_ready = False
    reader = FrameReader(camera)
    meter = LowLightMeter()
    butterflies = ButterflyParticleSystem()
    orb = LightOrbSystem()
    low_light_on = False
    set_orb_mode(orb, tracker, machine, args.orb)
    previous = last_effect = time.perf_counter()

    try:
        while not stop.is_set():
            frame = reader.read()
            if frame is None:
                print("Camera frame could not be read.")
                break

            # Yayın, çıktı boyutuyla açılır.
            if want_vcam and not vcam.active:
                want_vcam = vcam.start(frame.shape[1], frame.shape[0])
                if want_vcam and headless:
                    print("Arka planda çalışıyor. Çıkmak için Ctrl+C.")

            # El algılama ayrı iş parçacığındadır ve beklenmez: her karede en son
            # hazır sonuç kullanılır.
            low_light = meter.update(frame)
            tracker.low_light_factor = low_light
            if (low_light > config.LOW_LIGHT_ON) != low_light_on and (
                low_light > config.LOW_LIGHT_ON or low_light < config.LOW_LIGHT_OFF
            ):
                low_light_on = low_light > config.LOW_LIGHT_ON
                print(f"Düşük ışık modu: {'AÇIK' if low_light_on else 'KAPALI'} "
                      f"(parlaklık {meter.mean_luma:.0f})")
            detection.submit(frame)
            person_mask = segmenter.process(frame)
            control = machine.state
            latest = detection.poll()
            if latest is not None:
                hands = latest
                control = machine.update(hands, (frame.shape[1], frame.shape[0]))
                if control.mode_switch:  # 3 parmak: LIGHTING <-> ORB_PASS
                    control.mode_switch = False
                    set_orb_mode(orb, tracker, machine, not orb.enabled)
                    print(f"Mod: {'ORB PASS' if orb.enabled else 'LIGHTING'} (3 parmak)")
                    control = machine.state
            if control.lantern or engine.lantern_level > 0.0:
                control.lantern_color = theme_color(control) or (235, 245, 255)
            audio_mod = audio_state = None
            if audio_on:
                # Kilitsiz okuma: ses iş parçacığı beklenmez.
                audio_state = audio.get_state()
                audio_now = time.perf_counter()
                audio_step = audio_now - audio_dt_mark
                audio_mod = audio_map.update(audio_state, len(control.regions), audio_step)
                audio_dt_mark = audio_now
                orb.set_audio(audio_state, audio_step, audio_map.style_name == "BEAT")
            else:
                orb.set_audio(None, 0.0)
            # Kelebekler ve ışık topu hem önizlemede hem yayında görünür.
            effect_now = time.perf_counter()
            effect_dt, last_effect = effect_now - last_effect, effect_now
            output = render_scene(engine, orb, butterflies, frame, control, hands, effect_dt,
                                  person_mask, low_light, audio_mod, audio_state)

            # Yayına iskelet, seçim çerçevesi ve HUD çizilmeden önceki temiz kare gider.
            if vcam.active:
                want_vcam = vcam.send(output)

            if headless and not want_vcam:
                headless = False
                print("Normal önizleme moduyla devam ediliyor.")
            if headless:
                # Ekranda HUD olmadığı için kilit durumu terminale yazılır.
                if control.locked != was_locked:
                    was_locked = control.locked
                    print("Kilit: LOCKED" if was_locked else "Kilit: ACTIVE")
                if len(control.regions) != region_count:
                    region_count = len(control.regions)
                    print(f"Bölge sayısı: {region_count}" if region_count else "Bölge: tam ekran")
                continue

            if show_skeleton:
                for hand in hands:
                    tracker.draw(output, hand)

            if recorder.update():
                print(f"Kayıt bitti: {recorder.last_path}")
            now = time.perf_counter()
            instant = 1.0 / max(now - previous, 1e-6)
            previous = now
            fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant

            if show_hud:
                draw_regions(output, control.regions, control.selected_region_idx,
                             control.editing_region_id)
                if not control.orb_mode and not control.lantern and not control.locked:
                    draw_region_toolbar(output, control)
            if control.hover_point:
                draw_hover(output, control.hover_point, control.hover_progress, control.hover_exit)
            if control.hold_point:
                draw_hold(output, control.hold_point, control.hold_progress, control.hold_label)
            if control.clear_point:
                draw_hold(output, control.clear_point, control.clear_progress, "CLEAR ALL",
                          (60, 60, 255))
            if control.wheel_center is not None:
                draw_color_wheel(output, control)
            if control.framing_roi:
                draw_framing(output, control.framing_roi, control.framing_progress)
            if control.lantern_ring_point:
                draw_hold(output, control.lantern_ring_point, control.lantern_ring_progress, "LANTERN")
            if control.three_point:
                draw_hold(output, control.three_point, control.three_progress, "SWITCH MODE")
            # Etiketler tekerlekten sonra çizilir, yoksa bitişik elinki altında kalır.
            if show_skeleton or show_help:
                for hand in hands:
                    draw_pose_label(output, hand)
            if show_skeleton and hands:
                draw_debug_block(output, hands[0])
            if show_skeleton and audio_on:
                draw_audio_debug(output, audio)
            if show_skeleton and orb.holder is not None:
                holder = next((h for h in hands if h.hand_id == orb.holder), None)
                if holder is not None:
                    draw_orb_speed(output, holder, config.ORB_THROW_SPEED_THRESHOLD)
            if show_hud:
                draw_hud(output, fps, control, vcam.active,
                         audio_hud_text(audio, audio_map) if audio_on else "")
                if audio_on and audio_state is not None and audio_state.available:
                    draw_audio_meter(output, audio_state)  # H ile HUD gizlenince çubuklar da gizlenir
                if machine.notice:
                    draw_notice(output, machine.notice)
            if show_help:
                draw_help(output, orb.enabled)
            if recorder.active:
                draw_rec(output, config.RECORD_SECONDS - recorder.elapsed)
            if not window_ready:
                window_ready = True
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW, *PREVIEW_SIZE)
            cv2.imshow(WINDOW, output)

            key = cv2.waitKey(1) & 0xFF
            if key == ESC:
                break
            if key in (ord("d"), ord("D")):
                show_skeleton = not show_skeleton
            if key in (ord("h"), ord("H")):
                show_hud = not show_hud
            if key in (ord("k"), ord("K"), ord("?")):
                show_help = not show_help
            if key in (ord("m"), ord("M")):
                audio_on = not audio_on
                if audio_on:
                    audio.start()
                    audio_dt_mark = time.perf_counter()
                else:
                    audio.stop()
                print(f"Ses tepkili isik: {'ACIK' if audio_on else 'KAPALI'}")
            if key in (ord("s"), ord("S")) and audio_on:
                print(f"Ses kaynagi: {audio.toggle_source()}")
                audio_dt_mark = time.perf_counter()
            if key in (ord("a"), ord("A")) and audio_on:
                print(f"Ses stili: {audio_map.cycle_style()}")
            if key in (ord("b"), ord("B")):
                if recorder.active:
                    print(f"Kayıt durduruldu: {recorder.stop()}")
                else:
                    recorder.start()
                    print(f"Kayıt başladı ({config.RECORD_SECONDS:.0f} sn)")
            if key in (ord("t"), ord("T")):
                set_orb_mode(orb, tracker, machine, not orb.enabled)
                print(f"Mod: {'ORB PASS' if orb.enabled else 'LIGHTING'}")
            elif orb.enabled:
                # ORB_PASS: yalnızca top tuşları; aydınlatma tuşları (L kilit, Z, R, TAB, 1-9) yok sayılır.
                if key in (ord("c"), ord("C")):
                    orb.cycle_color()
                elif key in (ord("x"), ord("X")):
                    orb.clear()
                elif key in (ord("l"), ord("L")):
                    orb.toggle_grip()
            else:
                if key in (ord("o"), ord("O")):
                    machine.toggle_lights()
                if key in (ord("l"), ord("L")):
                    machine.toggle_lock()
                if key == TAB:
                    machine.cycle_region()
                if ord("1") <= key <= ord("9"):
                    machine.select_region(key - ord("0"))
                if key in (ord("z"), ord("Z")):
                    machine.delete_region()
                if key in (ord("r"), ord("R")):
                    machine.clear_rois()
                if key in (ord("u"), ord("U")):
                    machine.undo()
            if key in (ord("v"), ord("V")):
                want_vcam = not vcam.active  # açma bir sonraki karede yapılır
                if not want_vcam:
                    vcam.close()
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        vcam.close()
        reader.close()  # okuma bitmeden kamera bırakılmaz
        camera.release()
        detection.close()
        recorder.stop()
        recorder.wait()
        audio.stop()
        tracker.close()
        segmenter.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
