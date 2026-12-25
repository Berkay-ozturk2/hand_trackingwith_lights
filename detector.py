"""MediaPipe ile el algılama, kişi segmentasyonu ve hareket durum makinesi."""

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from enum import Enum

import cv2
import mediapipe as mp
import numpy as np

import colorwheel
import config
import regionbar

WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP = 9
PINKY_MCP = 17
PALM_POINTS = [0, 5, 9, 13, 17]  # bilek + parmak kökleri: avuç merkezi için
# (PIP, TIP) çiftleri: işaret, orta, yüzük, serçe
FINGER_JOINTS = ((6, 8), (10, 12), (14, 16), (18, 20))
NEIGHBOR_TIPS = ((8, 12), (12, 16), (16, 20))


@dataclass
class HandState:
    """Tek bir elin bir karedeki durumu."""

    finger_count: int
    fingers: tuple  # (başparmak, işaret, orta, yüzük, serçe)
    pinch_ratio: float  # başparmak-işaret ucu mesafesi / el referansı
    points: np.ndarray  # (21, 2) piksel koordinatları
    reference: float  # bilek-orta parmak kökü mesafesi (piksel)
    is_pinching: bool
    finger_gap: float  # komşu parmak uçları arası ortalama mesafe / el referansı
    is_fingers_together: bool  # dört parmak uzanmış ve bitişik
    is_fingers_spread: bool  # dört parmak uzanmış ve ayrık
    handedness: str = None  # MediaPipe etiketi "Left" / "Right"; bilinmiyorsa None
    is_ok_sign: bool = False  # başparmak-işaret ucu bitişik, orta/yüzük/serçe açık
    is_five_splayed: bool = False  # 5 parmak tam açık, başparmak avuç dışında (ORB portalı)
    hand_id: int = None  # kareler arası kısa süreli kimlik (HandTrackBook); yoksa None
    velocity: tuple = (0.0, 0.0)  # yumuşatılmış avuç merkezi hızı (vx, vy), piksel/sn
    reach: tuple = ()  # işaret, orta, yüzük, serçe uzanma oranları (debug göstergesi)
    thumb_splay: float = 0.0  # başparmak ucu - işaret kökü / el boyu (FIVE_THUMB_SPLAY_MIN ile kıyaslanır)

    @property
    def center(self):
        """Avuç merkezi: bilek ile dört parmak kökünün ortalaması (piksel)."""
        x, y = self.points[PALM_POINTS].mean(axis=0)
        return float(x), float(y)

    @property
    def palm_facing(self):
        """Avuç içi kameraya dönükse True, sırtı dönükse False; belirsizse (kenardan, etiketsiz) None.

        Bilekten işaret ve serçe köküne giden vektörlerin çarpımının işareti, avuç içinin
        hangi yüzü gösterdiğini verir; işaretin anlamı eli sağ/sol etiketine göre döner.
        """
        if self.handedness is None:
            return None
        a = self.points[INDEX_MCP] - self.points[WRIST]
        b = self.points[PINKY_MCP] - self.points[WRIST]
        cross = float(a[0] * b[1] - a[1] * b[0]) / self.reference ** 2
        if abs(cross) < config.BUTTERFLY_PALM_MIN_CROSS:
            return None
        return (cross > 0) == (self.handedness == "Right")

    @property
    def pose(self):
        """Kare başına tek hesap: HandState analizden sonra değişmez, sonuç önbelleğe alınır."""
        pose = self.__dict__.get("_pose")
        if pose is None:
            pose = self.__dict__["_pose"] = classify(self)
        return pose

    @property
    def pinch_point(self):
        x, y = (self.points[THUMB_TIP] + self.points[INDEX_TIP]) / 2
        return float(x), float(y)

    @property
    def palm_center(self):
        x, y = self.points[MIDDLE_MCP]
        return float(x), float(y)


def analyze_hand(points, handedness=None, prev_fingers=None):
    """21 piksel noktasından HandState üretir; el boyutu sıfırsa None döner.

    prev_fingers: aynı elin önceki karedeki (işaret, orta, yüzük, serçe) durumu. Verilirse
    çift eşikli histerezis uygulanır: kapalı parmak FINGER_OPEN_MARGIN üstünde açılır, açık
    parmak FINGER_CLOSE_MARGIN altında kapanır. Verilmezse tek eşik (FINGER_EXTEND_MARGIN).
    """
    def dist(a, b):
        return float(np.linalg.norm(points[a] - points[b]))

    reference = dist(WRIST, MIDDLE_MCP)
    if reference < 1e-6:
        return None

    thumb = (
        (dist(THUMB_TIP, PINKY_MCP) - dist(THUMB_IP, PINKY_MCP)) / reference
        > config.THUMB_EXTEND_MARGIN
        and dist(THUMB_TIP, INDEX_MCP) / reference > config.THUMB_MIN_SPREAD
    )
    reach = [(dist(WRIST, tip) - dist(WRIST, pip)) / reference for pip, tip in FINGER_JOINTS]
    if prev_fingers is None:
        others = tuple(r > config.FINGER_EXTEND_MARGIN for r in reach)
    else:
        others = tuple(
            r > (config.FINGER_CLOSE_MARGIN if was_open else config.FINGER_OPEN_MARGIN)
            for r, was_open in zip(reach, prev_fingers)
        )
    fingers = (thumb, *others)
    pinch_ratio = dist(THUMB_TIP, INDEX_TIP) / reference
    is_pinching = (
        pinch_ratio < config.PINCH_SELECT_THRESHOLD
        and dist(WRIST, INDEX_TIP) / reference > config.PINCH_INDEX_REACH
    )
    extended = all(others)
    # OK: orta, yüzük, serçe tam açık ve dik olmalı; gevşek/yarı kapalı el PINCH kalır.
    axis = points[MIDDLE_MCP] - points[WRIST]
    ok_fingers = True
    for mcp, tip in ((9, 12), (13, 16), (17, 20)):
        tip_reach = dist(WRIST, tip) / max(dist(WRIST, mcp), 1e-6)
        direction = points[tip] - points[mcp]
        norm = float(np.linalg.norm(direction)) * reference
        upright = norm > 1e-6 and float(np.dot(direction, axis)) / norm > config.OK_SIGN_UPRIGHT_COS
        ok_fingers = ok_fingers and tip_reach > config.OK_SIGN_REACH and upright
    # Başparmak da tam açık: ucu işaret kökünden uzak. Gevşek açık el, THREE (serçe kapalı) ve
    # OK halkası (pinch_ratio küçük) bu yüzden karışmaz.
    five_splayed = (
        all(fingers)
        and dist(THUMB_TIP, INDEX_MCP) / reference > config.FIVE_THUMB_SPLAY_MIN
        and pinch_ratio > config.OK_SIGN_MAX_PINCH
    )
    gap = sum(dist(a, b) for a, b in NEIGHBOR_TIPS) / len(NEIGHBOR_TIPS) / reference
    return HandState(
        finger_count=sum(fingers),
        fingers=fingers,
        pinch_ratio=pinch_ratio,
        points=points,
        reference=reference,
        is_pinching=is_pinching,
        finger_gap=gap,
        is_fingers_together=extended and gap < config.FINGERS_TOGETHER_MAX,
        is_fingers_spread=extended and gap > config.FINGERS_SPREAD_MIN,
        handedness=handedness,
        is_ok_sign=pinch_ratio < config.OK_SIGN_MAX_PINCH and all(others[1:]) and ok_fingers,
        is_five_splayed=five_splayed,
        reach=tuple(float(r) for r in reach),
        thumb_splay=dist(THUMB_TIP, INDEX_MCP) / reference,
    )


def hands_from_landmarks(raw):
    """[(sağ/sol etiketi, (21, 2) piksel noktaları)] -> HandState listesi (canlı ve kayıttan oynatma ortak)."""
    hands = []
    for side, points in raw:
        hand = analyze_hand(np.asarray(points, dtype=np.float32), side)
        if hand:
            hands.append(hand)
    return hands


class OneEuroFilter2D:
    """(N, 2) noktaları için vektörel One Euro filtresi: yavaşken sakin, hızlıyken gecikmesiz."""

    def __init__(self):
        self._x = None
        self._dx = None
        self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, points, t):
        points = np.asarray(points, dtype=np.float32)
        if self._x is None or t - self._t > config.ONE_EURO_MAX_GAP or t <= self._t:
            self._x, self._dx, self._t = points.copy(), np.zeros_like(points), t
            return points
        dt = t - self._t
        raw_speed = (points - self._x) / dt
        self._dx = self._dx + self._alpha(config.ONE_EURO_D_CUTOFF, dt) * (raw_speed - self._dx)
        speed = np.hypot(self._dx[:, 0], self._dx[:, 1])[:, None]
        alpha = self._alpha(config.ONE_EURO_MIN_CUTOFF + config.ONE_EURO_BETA * speed, dt)
        self._x = (self._x + alpha * (points - self._x)).astype(np.float32)
        self._t = t
        return self._x.copy()


class Gesture(Enum):
    NONE = "none"
    FIST = "fist"
    DIMMER = "dimmer"
    VICTORY = "victory"
    OPEN = "open"
    SHAKA = "shaka"
    TOGETHER = "fingers_together"
    # İki el kombinasyonları
    OPEN_PAIR = "open_pair"
    PINCH_PAIR = "pinch_pair"
    COLOR_WHEEL = "color_wheel"
    VICTORY_PAIR = "victory_pair"
    BUTTERFLY = "butterfly"
    # Tek el
    OK_SIGN = "ok_sign"
    THREE = "three"  # işaret+orta+yüzük açık, serçe kapalı: mod geçişi


OPEN_POSES = (Gesture.OPEN, Gesture.TOGETHER)


def classify(hand):
    if hand is None:
        return Gesture.NONE
    if hand.is_ok_sign:
        # PINCH'te diğer üç parmak kapalıdır; burada açıktır, bu yüzden karışmazlar.
        return Gesture.OK_SIGN
    if hand.finger_count == 0:
        # Diğer parmakları kapalı bir kıskaç yumruk sayılmaz.
        return Gesture.NONE if hand.is_pinching else Gesture.FIST
    if hand.fingers[1:] == (True, True, True, False) and hand.pinch_ratio > config.OK_SIGN_MAX_PINCH:
        # Başparmak açık olsa da OPEN (4+ parmak) sayılmasın; OK halkasında pinch_ratio küçüktür.
        return Gesture.THREE
    if hand.is_fingers_together:
        return Gesture.TOGETHER
    if hand.finger_count >= 4:
        return Gesture.OPEN
    if hand.fingers == (True, False, False, False, True):
        return Gesture.SHAKA
    # Başparmak sayılmaz: dimmer'da açılıp kapanan parmak odur.
    index, middle, ring, pinky = hand.fingers[1:]
    if ring or pinky or not index:
        return Gesture.NONE
    return Gesture.VICTORY if middle else Gesture.DIMMER


def combine(hands, wheel_active=False):
    """Karedeki ellerin tamamından tek bir hareket etiketi çıkarır.

    İki el varken yalnızca iki el komutları (ve Shaka) geçerlidir. wheel_active: renk tekeri
    şu an açık (kapanması için açılmasından daha gevşek koşul aranır).
    """
    hands = hands[:2]
    poses = [hand.pose for hand in hands]
    if Gesture.SHAKA in poses and len(hands) < 2:
        return Gesture.SHAKA
    if len(hands) < 2:
        pose = poses[0] if poses else Gesture.NONE
        return Gesture.OPEN if pose is Gesture.TOGETHER else pose

    if all(hand.is_pinching for hand in hands):
        return Gesture.PINCH_PAIR
    if is_butterfly(hands, poses):
        return Gesture.BUTTERFLY  # açık el çifti olduğu için OPEN_PAIR'den önce bakılır
    if all(pose is Gesture.VICTORY for pose in poses):
        return Gesture.VICTORY_PAIR
    if all(pose in OPEN_POSES for pose in poses):
        return Gesture.OPEN_PAIR
    if Gesture.DIMMER in poses:
        other = hands[1 - poses.index(Gesture.DIMMER)]
        if other.pose in OPEN_POSES:
            return Gesture.COLOR_WHEEL  # bitişik de açık da avuç tekerlek taşır
    if wheel_active:
        # Histerezis: tekerlek zaten açıkken avuç elinin 1-2 karelik kararsızlığı (gevşeyen
        # parmaklar) ya da işaret elinin zafer'e kayması tekerleği kapatmaz.
        for pointer, palm in ((0, 1), (1, 0)):
            if (hands[pointer].pose in (Gesture.DIMMER, Gesture.VICTORY)
                    and not hands[palm].is_pinching
                    and hands[palm].pose is not Gesture.THREE
                    and hands[palm].finger_count >= config.WHEEL_STICKY_FINGERS):
                return Gesture.COLOR_WHEEL
    if Gesture.SHAKA in poses and not any(h.is_pinching for h in hands):
        return Gesture.SHAKA  # iki elde en düşük öncelik; kilit için ayrıca uzun tutma gerekir
    return Gesture.NONE


def is_butterfly(hands, poses):
    """İki elde dört parmak açık, avuçlar kameraya dönük, başparmak uçları birbirine yakın."""
    first, second = hands
    if not all(pose in OPEN_POSES for pose in poses):
        return False
    if not all(all(hand.fingers[1:]) and hand.palm_facing for hand in hands):
        return False
    gap = float(np.linalg.norm(first.points[THUMB_TIP] - second.points[THUMB_TIP]))
    return gap / ((first.reference + second.reference) / 2) < config.BUTTERFLY_THUMB_MAX


def two_hand_radius(first, second):
    """Avuçlar arası normalize mesafeden spot yarıçapı."""
    gap = float(np.linalg.norm(np.subtract(first.palm_center, second.palm_center)))
    gap /= (first.reference + second.reference) / 2
    t = (gap - config.TWO_HAND_DIST_MIN) / (config.TWO_HAND_DIST_MAX - config.TWO_HAND_DIST_MIN)
    t = min(max(t, 0.0), 1.0)
    low, high = config.TWO_HAND_SPOT_MIN_RADIUS, config.TWO_HAND_SPOT_MAX_RADIUS
    return low + t * (high - low)


def pinch_to_dimmer(pinch_ratio):
    t = (pinch_ratio - config.PINCH_MIN) / (config.PINCH_MAX - config.PINCH_MIN)
    t = min(max(t, 0.0), 1.0)
    return config.DIMMER_MIN + t * (1.0 - config.DIMMER_MIN)


@dataclass
class ControlState:
    """Durum makinesinin ışık motoruna verdiği hedef değerler."""

    mode_index: int = 0
    lights_off: bool = False
    split_rim: bool = True  # G tuşu: kişinin sol ve sağ kenarı ayrı renkte
    bokeh: str = "OFF"  # F tuşu: config.BACKGROUND_BLUR kademesi
    back_aura: str = "OFF"  # E tuşu: config.BACK_AURA_MODES
    paint_mode: str = "OFF"  # W tuşu: config.PAINT_MODES (ışıkla çizim)
    dimmer: float = 1.0
    spot_active: bool = False
    spot_center: tuple = None  # el görünmüyorsa None
    spot_radius: float = None  # None: config.SPOT_RADIUS
    regions: list = field(default_factory=list)  # [RegionState]; boş: tüm kare
    selected_region_idx: int = None  # düzenlenen bölgenin listedeki sırası
    hover_point: tuple = None  # seçim halkasının yeri
    hover_progress: float = 0.0  # 0..1
    hover_exit: bool = False  # halka boşlukta doluyor: dolunca düzenleme odağından çıkılır
    editing_region_id: int = None  # Düzenleme Odağındaki bölgenin id'si; None: odak yok
    toolbar_rects: tuple = ()  # odaktaki bölgenin çubuk düğmeleri (x1, y1, x2, y2)
    toolbar_hover: int = None  # parmağın üstündeki düğme
    toolbar_progress: float = 0.0  # 0..1
    toolbar_fired: int = None  # az önce tetiklenen düğme (bekleme süresince)
    framing_roi: tuple = None  # seçilmekte olan, henüz kaydedilmemiş bölge
    framing_progress: float = 0.0  # 0..1
    custom_rgb: tuple = None  # (R, G, B); None: hazır modlar
    wheel_center: tuple = None  # None: renk tekeri kapalı
    wheel_pick: tuple = None  # seçilen rengin tekerlek merkezine göre konumu (dx, dy)
    gesture: Gesture = Gesture.NONE
    locked: bool = config.START_LOCKED
    hold_point: tuple = None  # tutarak tetiklenen komutun (OK, çift zafer) dolum halkası
    hold_progress: float = 0.0  # 0..1
    hold_label: str = ""  # yalnızca ASCII
    butterfly: bool = False  # kelebek pozu sürüyor
    flap_intensity: float = 0.0  # 0..1; parmak uçlarının bileğe göre dikey hızı
    butterfly_origin: tuple = None  # iki başparmak ucunun orta noktası
    butterfly_tips: tuple = ()  # iki elin işaret..serçe uçları
    clear_point: tuple = None  # CLEAR ALL kırmızı dolum halkasının yeri
    clear_progress: float = 0.0  # 0..1
    lantern: bool = False  # El Feneri etkin (yalnızca LIGHTING)
    lantern_point: tuple = None  # feneri taşıyan elin avuç merkezi; el yoksa son yer
    lantern_disperse: bool = False  # son çıkış avuç açarak mı (ışık odaya dağılır) yoksa sessiz mi
    lantern_color: tuple = None  # (B, G, R) demet rengi; main her karede doldurur
    lantern_ring_point: tuple = None  # yumruğun etrafındaki toplanma halkası
    lantern_ring_progress: float = 0.0  # 0..1
    three_point: tuple = None  # THREE tutulurken dolum halkasının yeri
    three_progress: float = 0.0  # 0..1
    mode_switch: bool = False  # THREE tamamlandı; main modu değiştirip temizler
    orb_mode: bool = False  # Işık Paslaşma modu açık (T tuşu)
    orb_status: str = ""  # HUD kapsülündeki yazı (ASCII); mod kapalıysa boş

    @property
    def mode(self):
        return config.LIGHTS_OFF if self.lights_off else config.MODES[self.mode_index]

    def cycle_bokeh(self):
        """F tuşu: bir sonraki arka plan bulanıklığı kademesine geçer ve adını döndürür."""
        levels = list(config.BACKGROUND_BLUR)
        self.bokeh = levels[(levels.index(self.bokeh) + 1) % len(levels)]
        return self.bokeh

    def cycle_back_aura(self):
        """E tuşu: kişi arkası ses katmanının bir sonraki moduna geçer ve adını döndürür."""
        modes = config.BACK_AURA_MODES
        self.back_aura = modes[(modes.index(self.back_aura) + 1) % len(modes)]
        return self.back_aura

    def cycle_paint(self):
        """W tuşu: ışıkla çizimin bir sonraki moduna geçer ve adını döndürür."""
        modes = config.PAINT_MODES
        self.paint_mode = modes[(modes.index(self.paint_mode) + 1) % len(modes)]
        return self.paint_mode

    @property
    def painting(self):
        """İşaret parmağı şu an kalem mi (yalnızca LIGHTING)."""
        return self.paint_mode != "OFF" and not self.orb_mode

    @property
    def editing(self):
        """Düzenleme odağındaki RegionState; yoksa None."""
        if self.editing_region_id is None:
            return None
        return next((r for r in self.regions if r.id == self.editing_region_id), None)

    @property
    def selected(self):
        """Düzenlenen RegionState; bölge yoksa None."""
        idx = self.selected_region_idx
        return None if idx is None else self.regions[idx]


class GestureStateMachine:
    """Debounce ve cooldown uygulayan hareket durum makinesi.

    Kadrajdaki eller önce tek bir harekete indirgenir (combine). Yumruk, zafer ve
    Shaka her tutuşta bir kez tetiklenir; yeniden tetiklemek için hareketi bırakmak
    gerekir. Kilitliyken yalnızca Shaka işlenir.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._candidate = Gesture.NONE
        self._count = 0
        self._run_since = clock()  # son ham hareketin başladığı an
        self._samples = deque()  # (zaman, ham hareket): kayan pencere
        self._fired = False
        self._last_trigger = float("-inf")
        self._last_lock_trigger = float("-inf")
        self._last_hand = clock()
        self._last_pair = float("-inf")  # iki elin birlikte görüldüğü son an
        self._roi_done = False  # bu kıskaçta iş bitti, bırakılmadan yenisi başlamaz
        self.state = ControlState()
        self._stop_framing()
        self._stop_wheel()
        self._stop_hover()
        self._stop_toolbar()
        self._last_widget = float("-inf")
        self._pickup = None  # seçim anındaki parmak arası; değişene kadar dimmer beklemede
        # Tutarak tetiklenen komutlar: hareket -> (süre, HUD yazısı, işlev)
        self._holds = {
            Gesture.OK_SIGN: (config.OK_SIGN_HOLD_SECONDS, "DELETE REGION", self.delete_region),
            Gesture.VICTORY_PAIR: (config.VICTORY_PAIR_HOLD_SECONDS, "SYNC REGIONS",
                                   self._sync_regions),
        }
        self._stop_hold()
        self._stop_butterfly()
        self._ratios = deque()  # (zaman, başparmak-işaret oranı); dimmer kilidi için
        self._dimmer_open = False
        self._fist_since = None  # yumruğun başladığı an (El Feneri)
        self._fist_seen = 0.0
        self._lantern_lost = None  # fenerde elin kaybolduğu an
        self._lantern_open = None  # fenerde elin açık kaldığı an
        self._three_since = None
        self._three_seen = 0.0
        self._last_switch = float("-inf")
        self._undo = []
        self._undo_tag = None
        self._undo_touch = float("-inf")
        self._notice = ""
        self._notice_until = float("-inf")
        self._victory_since = None
        self._shaka_two_since = None

    @property
    def notice(self):
        """Kısa süreli HUD bildirimi (ör. UNDO); süresi dolduysa boş yazı."""
        return self._notice if self._clock() < self._notice_until else ""

    def notify(self, text):
        """Kısa süreli HUD bildirimi gösterir (yalnızca ASCII)."""
        self._notice = text
        self._notice_until = self._clock() + config.NOTICE_SECONDS

    def _push_undo(self, tag=None):
        """Değişiklikten ÖNCE çağrılır. Aynı etiketli sürekli ayar (dimmer, tekerlek) tek adım sayılır."""
        now = self._clock()
        if tag is not None and tag == self._undo_tag and now - self._undo_touch < config.UNDO_COALESCE_SECONDS:
            self._undo_touch = now
            return
        state = self.state
        self._undo.append({
            "regions": [replace(r) for r in state.regions],
            "selected": state.selected_region_idx,
            "editing": state.editing_region_id,
            "mode_index": state.mode_index,
            "custom_rgb": state.custom_rgb,
            "dimmer": state.dimmer,
        })
        del self._undo[:-config.UNDO_LIMIT]
        self._undo_tag, self._undo_touch = tag, now

    def undo(self):
        """Son değişikliği geri alır (bölgeler, seçim, mod, renk, parlaklık). True: bir şey geri alındı."""
        state = self.state
        self._notice_until = self._clock() + config.NOTICE_SECONDS
        if not self._undo:
            self._notice = "NOTHING TO UNDO"
            return False
        snap = self._undo.pop()
        state.regions = snap["regions"]
        state.selected_region_idx = snap["selected"]
        state.editing_region_id = snap["editing"]
        state.mode_index = snap["mode_index"]
        state.custom_rgb = snap["custom_rgb"]
        state.dimmer = snap["dimmer"]
        state.wheel_pick = None
        self._pickup = None
        self._undo_tag = None
        self._stop_framing()
        self._stop_hover()
        self._stop_toolbar()
        self._notice = "UNDO"
        return True

    def set_orb_mode(self, enabled):
        """LIGHTING <-> ORB_PASS. ORB_PASS'te tüm aydınlatma hareketleri yok sayılır.

        Sahne ışıkları ve bölgeler olduğu gibi kalır; yalnızca eller gerektiren geçici
        etkileşimler (spot, çerçeve, tekerlek, seçim, tutma, kelebek) durdurulur.
        """
        state = self.state
        state.orb_mode = enabled
        if not enabled:
            state.orb_status = ""
        self._stop_spot()
        self._stop_framing()
        self._stop_wheel()
        self._stop_hover()
        self._stop_toolbar()
        self._stop_hold()
        self._stop_butterfly()
        self._reset_dimmer_lock()
        self._reset_debounce()
        state.gesture = Gesture.NONE
        self._stop_lantern(disperse=False)
        self._stop_three()
        self._last_switch = self._clock()  # T tuşu da THREE bekleme süresini başlatır
        self._roi_done = False
        self._fired = True  # geçiş anında tutulan hareket tetiklenmesin
        self._last_hand = self._clock()

    def toggle_lights(self):
        """O tuşu: tüm ışıkları kapatır/açar."""
        self.state.lights_off = not self.state.lights_off

    def cycle_mode(self):
        """N tuşu ve ZAFER: seçili bölgeyi, yoksa sahneyi sıradaki hazır moda geçirir."""
        state = self.state
        if state.lights_off:
            return
        self._push_undo()
        region = state.selected
        if region:
            index = (config.MODES.index(region.mode) + 1) % len(config.MODES)
            region.mode, region.custom_rgb = config.MODES[index], None
        else:
            state.mode_index = (state.mode_index + 1) % len(config.MODES)
            state.custom_rgb = None  # hazır modlara dön
        state.wheel_pick = None

    def adjust_dimmer(self, delta):
        """+/- tuşları: seçili bölgenin, yoksa sahnenin parlaklığını delta kadar değiştirir."""
        state = self.state
        if state.lights_off:
            return
        region = state.selected
        current = region.brightness if region else state.dimmer
        level = min(max(round(current + delta, 2), config.DIMMER_MIN), 1.0)
        if level == current:
            return  # sınırda: geri alma yığınına boş adım eklenmez
        self._push_undo("dim")
        if region:
            region.brightness = level
        else:
            state.dimmer = level

    def _stop_three(self):
        self._three_since = None
        self.state.three_point = None
        self.state.three_progress = 0.0

    def _stop_lantern(self, disperse):
        """Feneri bitirir; disperse=True ışığın odaya dağılmasını, False sessiz solmayı ister."""
        state = self.state
        if state.lantern:
            state.lantern_disperse = disperse
        state.lantern = False
        self._fist_since = None
        self._lantern_lost = self._lantern_open = None
        state.lantern_ring_point = None
        state.lantern_ring_progress = 0.0

    def _update_mode_switch(self, hands, now):
        """THREE yavaşça (hız < MODE_SWITCH_MAX_SPEED) 0.75 sn tutulursa mode_switch istenir."""
        state = self.state
        hand = None
        if (state.orb_mode or not state.locked) and now - self._last_switch >= config.MODE_SWITCH_COOLDOWN:
            hand = next((h for h in hands if h.pose is Gesture.THREE
                         and np.hypot(*h.velocity) < config.MODE_SWITCH_MAX_SPEED), None)
        if hand is None:
            if self._three_since is not None and now - self._three_seen > config.MODE_SWITCH_GRACE:
                self._stop_three()
            return
        if self._three_since is None:
            self._three_since = now
        self._three_seen = now
        cx, cy = hand.center
        top = float(hand.points[:, 1].min())
        state.three_point = (cx, max(top - config.UI_SCALE * 50, config.UI_SCALE * 40))
        state.three_progress = min((now - self._three_since) / config.MODE_SWITCH_THREE_HOLD_SECONDS, 1.0)
        if state.three_progress >= 1.0:
            state.mode_switch = True
            self._last_switch = now
            self._stop_three()

    def _update_lantern(self, hands, now):
        """LIGHTING: 2 sn kararlı yumruk El Feneri'ni açar; avuç açılınca ya da el kaybolunca kapanır.

        True dönerse fener etkindir ve diğer aydınlatma hareketleri bekletilir.
        """
        state = self.state
        if state.lantern:
            point = state.lantern_point
            hand = None
            if point is not None and hands:
                best = min(hands, key=lambda h: np.hypot(h.center[0] - point[0], h.center[1] - point[1]))
                if np.hypot(best.center[0] - point[0], best.center[1] - point[1]) <= config.LANTERN_TRACK_GATE:
                    hand = best
            if hand is None:
                self._lantern_open = None
                self._lantern_lost = self._lantern_lost or now
                if now - self._lantern_lost >= config.LANTERN_LOST_SECONDS:
                    self._stop_lantern(disperse=False)  # kilitli karanlıkta kalmasın
                    return False
                return True
            self._lantern_lost = None
            state.lantern_point = hand.center
            if hand.pose in OPEN_POSES:
                self._lantern_open = self._lantern_open or now
                if now - self._lantern_open >= config.LANTERN_OPEN_HOLD:
                    self._stop_lantern(disperse=True)
                    return False
            else:
                self._lantern_open = None
            return True

        fist = next((h for h in hands if h.pose is Gesture.FIST), None)
        if fist is None:
            if self._fist_since is not None and now - self._fist_seen > config.MODE_SWITCH_GRACE:
                self._stop_lantern(disperse=False)
            return False
        self._fist_since = self._fist_since or now
        self._fist_seen = now
        held = now - self._fist_since
        if held >= config.LANTERN_FIST_HOLD_SECONDS:
            self._stop_lantern(disperse=False)
            state.lantern, state.lantern_disperse = True, False
            state.lantern_point = fist.center
            self._stop_spot()
            self._stop_framing()
            self._stop_wheel()
            self._stop_hover()
            self._stop_toolbar()  # fener sürerken bölge çubuğu düğmeleri ekranda kalmasın
            self._stop_hold()
            self._stop_butterfly()
            self._reset_dimmer_lock()
            self._reset_debounce()
            state.gesture = Gesture.NONE
            return True
        if held >= config.LANTERN_RING_START:
            state.lantern_ring_point = fist.center
            state.lantern_ring_progress = (
                (held - config.LANTERN_RING_START) / (config.LANTERN_FIST_HOLD_SECONDS - config.LANTERN_RING_START)
            )
        return False

    def toggle_lock(self):
        self._set_locked(not self.state.locked)

    def _set_locked(self, locked):
        self.state.locked = locked
        # Geçiş anında tutulan hareket bırakılmadan tetiklenmesin.
        self._fired = True
        self._last_hand = self._clock()
        if locked:
            self._stop_spot()
            self._stop_framing()
            self._stop_wheel()
            self._stop_hover()
            self._stop_toolbar()

    def clear_rois(self):
        """Tüm bölgeleri siler, tam ekran moduna döner (U ile geri alınabilir)."""
        if self.state.regions:
            self._push_undo()
        self.state.regions = []
        self.state.editing_region_id = None
        self._select(None)
        self._stop_framing()

    def delete_region(self):
        """Seçili bölgeyi (seçili yoksa sonuncuyu) siler; kalanlardan sonuncusu seçilir."""
        state = self.state
        if state.regions:
            self._push_undo()
            idx = state.selected_region_idx
            idx = len(state.regions) - 1 if idx is None else idx
            state.regions = state.regions[:idx] + state.regions[idx + 1:]
            state.editing_region_id = None
            self._select(len(state.regions) - 1 if state.regions else None)
        self._stop_framing()

    def select_region(self, number):
        """#number numaralı bölgeyi seçer; yoksa bir şey değişmez."""
        for idx, region in enumerate(self.state.regions):
            if region.id == number:
                self._select(idx)

    def cycle_region(self):
        """Sıradaki bölgeye geçer."""
        state = self.state
        if state.regions:
            idx = state.selected_region_idx
            self._select(0 if idx is None else (idx + 1) % len(state.regions))

    def _select(self, idx):
        if idx != self.state.selected_region_idx:
            self.state.selected_region_idx = idx
            self.state.editing_region_id = None  # seçim başka yoldan değişti: odak biter
            self.state.wheel_pick = None  # tekerlek işareti önceki bölgenindi
            self._pickup = None

    def _add_region(self, bbox):
        """Etkin ışık ayarlarını miras alan bölge ekler ve seçer."""
        self._push_undo()
        state = self.state
        source = state.selected
        used = {region.id for region in state.regions}
        number = next(n for n in range(1, len(used) + 2) if n not in used)
        region = config.RegionState(
            id=number,
            bbox=bbox,
            mode=source.mode if source else config.MODES[state.mode_index],
            custom_rgb=source.custom_rgb if source else state.custom_rgb,
            brightness=source.brightness if source else state.dimmer,
        )
        state.regions = [*state.regions, region]
        self._select(len(state.regions) - 1)
        state.editing_region_id = region.id  # çubuk yeni bölgede hazır gelir

    def _stop_spot(self):
        self.state.spot_active = False
        self.state.spot_center = None
        self.state.spot_radius = None

    def _stop_framing(self):
        self.state.framing_roi = None
        self.state.framing_progress = 0.0
        self._anchor = None
        self._anchor_since = 0.0
        self._smooth_rect = None
        self._close_since = None
        self.state.clear_point = None
        self.state.clear_progress = 0.0

    def _stop_wheel(self):
        self.state.wheel_center = None
        self._smooth_tip = None

    def _stop_hold(self):
        self.state.hold_point = None
        self.state.hold_progress = 0.0
        self.state.hold_label = ""
        self._hold_gesture = None
        self._hold_since = 0.0
        self._hold_done = False

    def _stop_butterfly(self):
        state = self.state
        state.butterfly = False
        state.flap_intensity = 0.0
        state.butterfly_origin = None
        state.butterfly_tips = ()
        self._flap_prev = None  # (zaman, her elin parmak ucu yüksekliği)

    def _sync_regions(self):
        """Seçili bölgenin renk ve ışık modunu tüm bölgelere yayar; bölge yoksa sonraki tema."""
        state = self.state
        if state.lights_off:
            return
        self._push_undo()
        if state.regions:
            source = state.selected
            mode = source.mode if source else config.MODES[state.mode_index]
            custom = source.custom_rgb if source else state.custom_rgb
            for region in state.regions:
                region.mode, region.custom_rgb = mode, custom
        else:
            state.mode_index = (state.mode_index + 1) % len(config.MODES)
            state.custom_rgb = None
        state.wheel_pick = None

    def _update_hold(self, gesture, hands):
        """OK ve çift zafer gibi komutlar hareket yeterince tutulunca bir kez çalışır."""
        state = self.state
        spec = self._holds.get(gesture)
        if gesture is Gesture.OK_SIGN and (
                len(hands) != 1
                or self._clock() - self._last_pair < config.OK_SIGN_PAIR_GUARD):
            # OK yalnızca tek elle; ikinci el (PINCH_PAIR çizimi) sayacı tamamen sıfırlar.
            self._stop_hold()
            return
        if spec is None or (self._candidate is not gesture and self._diverged()):
            self._stop_hold()
            return
        if self._candidate is not gesture or not hands:
            return  # tek karelik algılama hatası sayacı sıfırlamasın
        seconds, label, action = spec
        now = self._clock()
        if self._hold_gesture is not gesture:
            self._hold_gesture, self._hold_since, self._hold_done = gesture, now, False
        if self._hold_done:
            return
        held = now - self._hold_since
        if gesture is Gesture.OK_SIGN:
            # Giriş beklemesi: ikinci el kıskaç için kadraja girerken ilk elin OK'i sayaç başlatmasın.
            held -= config.OK_SIGN_ENTRY_SECONDS
            if held < 0.0:
                return
        if held >= seconds:
            action()
            self._hold_done = True
            state.hold_point, state.hold_progress, state.hold_label = None, 0.0, ""
            return
        centers = np.mean([hand.palm_center for hand in hands[:2]], axis=0)
        state.hold_point = (float(centers[0]), float(centers[1]))
        state.hold_progress = held / seconds
        state.hold_label = label

    def _update_butterfly(self, gesture, hands):
        """Kelebek pozunda başparmak ortası, parmak uçları ve kanat çırpma yoğunluğunu günceller."""
        state = self.state
        if gesture is not Gesture.BUTTERFLY or state.lights_off:
            self._stop_butterfly()
            return
        state.butterfly = True
        if len(hands) < 2:
            return  # el bir an kayboldu: son değerler korunur
        pair = sorted(hands[:2], key=lambda hand: float(hand.points[WRIST][0]))
        state.butterfly_origin = tuple(
            float(v) for v in (pair[0].points[THUMB_TIP] + pair[1].points[THUMB_TIP]) / 2
        )
        tips = [hand.points[tip] for hand in pair for tip in (8, 12, 16, 20)]
        state.butterfly_tips = tuple((float(x), float(y)) for x, y in tips)
        # Parmak uçlarının bileğe göre yüksekliği: elin kendi hareketi sayılmaz, çırpma sayılır.
        heights = np.array([
            (hand.points[[8, 12, 16, 20], 1].mean() - hand.points[WRIST][1]) / hand.reference
            for hand in pair
        ])
        now = self._clock()
        if self._flap_prev is not None:
            then, before = self._flap_prev
            dt = now - then
            if 1e-3 < dt < 0.25:
                speed = float(np.abs(heights - before).mean() / dt)
                target = (speed - config.FLAP_DEADZONE) / (config.FLAP_SPEED_MAX - config.FLAP_DEADZONE)
                target = min(max(target, 0.0), 1.0)
                state.flap_intensity += config.EMA_FLAP * (target - state.flap_intensity)
            elif dt >= 0.25:
                state.flap_intensity = 0.0
        self._flap_prev = (now, heights)

    def _dimmer_unlocked(self, ratio):
        """Dimmer yalnızca belirgin bir açma/kapama hareketinden sonra çalışır.

        Parmakla bölgeye giderken oran küçük titreşimlerle oynar; bu pencerede
        DIMMER_ENGAGE_DELTA kadar değişmedikçe parlaklığa dokunulmaz. Oran
        DIMMER_IDLE_SECONDS boyunca durulursa dimmer yeniden kilitlenir.
        """
        now = self._clock()
        history = self._ratios
        history.append((now, ratio))
        while history and now - history[0][0] > max(config.DIMMER_IDLE_SECONDS, config.DIMMER_ENGAGE_WINDOW):
            history.popleft()
        recent = [r for t, r in history if now - t <= config.DIMMER_ENGAGE_WINDOW]
        if max(recent) - min(recent) >= config.DIMMER_ENGAGE_DELTA:
            self._dimmer_open = True
        elif self._dimmer_open and now - history[0][0] >= config.DIMMER_IDLE_SECONDS * 0.95:
            values = [r for _, r in history]
            if max(values) - min(values) < config.DIMMER_IDLE_DELTA:
                self._dimmer_open = False
        return self._dimmer_open

    def _reset_dimmer_lock(self):
        self._ratios.clear()
        self._dimmer_open = False

    def _stop_toolbar(self):
        state = self.state
        state.toolbar_rects = ()
        state.toolbar_hover = None
        state.toolbar_progress = 0.0
        state.toolbar_fired = None
        self._tb_button = None
        self._tb_since = 0.0
        self._tb_miss = None
        self._tb_done = False

    def _stop_hover(self):
        self.state.hover_point = None
        self.state.hover_progress = 0.0
        self.state.hover_exit = False
        self._hover_region = None
        self._hover_anchor = None
        self._hover_since = 0.0
        self._hover_done = False

    def update(self, hands, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT)):
        """El listesini işler. frame_size: (genişlik, yükseklik)."""
        now = self._clock()
        state = self.state
        self._update_mode_switch(hands, now)
        if state.orb_mode:
            self._last_hand = now  # ORB_PASS'te otomatik kilit de çalışmaz
            return state  # kesin mod ayrımı: hiçbir aydınlatma hareketi işlenmez
        if not state.locked and self._update_lantern(hands, now):
            # El Feneri sürerken bölge, renk, dimmer ve zafer hareketleri bekler.
            self._last_hand = now
            self._fired = True
            return state
        if state.locked:
            self._stop_lantern(disperse=False)
        raw = combine(hands, state.gesture is Gesture.COLOR_WHEEL)
        if len(hands) >= 2:
            self._last_pair = now
        elif now - self._last_pair < config.TWO_HAND_RELEASE_COOLDOWN and raw is not Gesture.SHAKA:
            raw = Gesture.NONE  # eller inerken ışık yanlışlıkla değişmesin
        if state.painting and raw in (Gesture.DIMMER, Gesture.COLOR_WHEEL):
            raw = Gesture.NONE  # işaret parmağı kalemdir: parlaklık ve renk tekeri çalışmaz
        if raw is Gesture.PINCH_PAIR or len(hands) >= 2 and any(h.is_pinching for h in hands):
            # Bölge çizimi başlıyor: tek el dimmer/silme/seçim sayaçları sıfırlanır.
            self._stop_hold()
            self._stop_hover()
            self._stop_toolbar_dwell()
            self._reset_dimmer_lock()
        self._debounce(raw)
        gesture = state.gesture

        if hands:
            self._last_hand = now
        elif not state.locked and now - self._last_hand >= config.AUTO_LOCK_SECONDS:
            self._set_locked(True)

        if gesture is Gesture.SHAKA and len(hands) >= 2:
            self._shaka_two_since = self._shaka_two_since or now
        else:
            self._shaka_two_since = None
        if gesture is Gesture.SHAKA:
            # İki el kadrajdayken kilit için daha uzun kararlı tutma gerekir.
            steady = self._shaka_two_since is None or now - self._shaka_two_since >= config.SHAKA_TWO_HAND_HOLD_SECONDS
            if steady and not self._fired and now - self._last_lock_trigger >= config.LOCK_COOLDOWN:
                self._set_locked(not state.locked)
                self._last_lock_trigger = now
        if state.locked:
            # Işık ayarı ve seçili bölgeler korunur, diğer hareketler yok sayılır.
            self._stop_spot()
            self._stop_framing()
            self._stop_wheel()
            self._stop_hover()
            self._stop_toolbar()
            self._stop_hold()
            self._stop_butterfly()
            self._reset_dimmer_lock()
            return state

        if gesture is Gesture.PINCH_PAIR:
            if len(hands) >= 2 and hands[0].is_pinching and hands[1].is_pinching:
                self._select_roi(hands[:2], frame_size, now)
        else:
            self._stop_framing()
            self._roi_done = False

        # Komutlar yalnızca hareket bu karede de görülüyorsa işlenir.
        current = self._candidate is gesture
        self._update_victory(gesture, hands, current, now)

        self._update_hold(gesture, hands)
        self._update_butterfly(gesture, hands)

        # Önce çubuk düğmeleri, sonra bölge odağı; ikisi de sürerken dimmer susar.
        holding = not state.painting and self._update_toolbar(hands, now, frame_size)
        if state.painting:
            self._stop_toolbar()  # odaktaki bölge korunur, çizim bitince çubuğu geri gelir
            self._stop_hover()
        elif holding:
            self._stop_hover()
        else:
            holding = self._update_hover(hands, now, frame_size)
        if gesture is Gesture.DIMMER and current:
            hand = next((h for h in hands if h.pose is Gesture.DIMMER), None)
            if hand:
                unlocked = self._dimmer_unlocked(hand.pinch_ratio)
                if unlocked and not holding and not state.lights_off:
                    self._dim(hand.pinch_ratio)
        elif gesture is not Gesture.DIMMER:
            self._reset_dimmer_lock()

        if gesture is Gesture.COLOR_WHEEL and not state.lights_off:
            if current and len(hands) >= 2:
                self._update_wheel(hands[:2], frame_size)
        else:
            self._stop_wheel()

        self._update_spot(gesture, hands)
        return state

    def _update_victory(self, gesture, hands, current, now):
        """Tek el ZAFER mod değiştirmeden önce VICTORY_HOLD_SECONDS sabit durmalı.

        1 -> 2 -> 3 parmak açarken geçilen anlık ZAFER ve çift ZAFER'e hazırlanan ilk el tetiklemez;
        iki el en son görüldükten sonra OK_SIGN_PAIR_GUARD süresince de tetiklenmez.
        """
        valid = (gesture is Gesture.VICTORY and len(hands) == 1
                 and now - self._last_pair >= config.OK_SIGN_PAIR_GUARD)
        if not valid or (not current and self._diverged()):
            self._victory_since = None
            return
        if not current:
            return  # tek karelik algılama hatası sayacı sıfırlamasın
        if self._victory_since is None:
            self._victory_since = now
        if now - self._victory_since >= config.VICTORY_HOLD_SECONDS:
            self._trigger(gesture)

    def _dim(self, pinch_ratio):
        if self._pickup is not None:
            if abs(pinch_ratio - self._pickup) < config.DIMMER_PICKUP:
                return
            self._pickup = None
        self._push_undo("dim")
        target = self.state.selected
        if target:
            target.brightness = pinch_to_dimmer(pinch_ratio)
        else:
            self.state.dimmer = pinch_to_dimmer(pinch_ratio)

    def _focus(self, region):
        """Bölgeyi seçer ve Düzenleme Odağına kilitler."""
        self._select(self.state.regions.index(region))
        self.state.editing_region_id = region.id

    def _region_at(self, x, y):
        """İşaret ucunu (sınır toleransıyla) kapsayan bölgelerden alanı en küçük olan."""
        margin = config.REGION_SELECT_MARGIN
        best = None
        for region in self.state.regions:
            x1, y1, x2, y2 = region.bbox
            if x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin:
                area = (x2 - x1) * (y2 - y1)
                if best is None or area <= best[0]:  # eşit alanda üstteki (sonraki) kazanır
                    best = (area, region)
        return best[1] if best else None

    def _update_toolbar(self, hands, now, frame_size):
        """Odaktaki bölgenin çubuğunda işaret parmağı bir düğmede durursa o bölgeye uygular.

        Parmak bir düğmenin üstündeyse True döner (bölge odağı ve dimmer beklemeli).
        """
        state = self.state
        region = state.editing
        if region is None or state.lights_off:
            if state.toolbar_rects or self._tb_button is not None:
                self._stop_toolbar()
            return False
        rects = regionbar.layout(region.bbox, frame_size)
        state.toolbar_rects = tuple(rects)
        if now - self._last_widget >= config.REGION_WIDGET_COOLDOWN:
            state.toolbar_fired = None

        if self._candidate is not Gesture.DIMMER or len(hands) != 1:
            if len(hands) != 1 or self._diverged():
                self._reset_toolbar_dwell()
            return False
        tip = hands[0].points[INDEX_TIP]
        button = regionbar.hit(rects, float(tip[0]), float(tip[1]))
        if button is None:
            # Tek karelik kayıp süreyi sıfırlamasın.
            if self._tb_button is not None:
                if self._tb_miss is None:
                    self._tb_miss = now
                if now - self._tb_miss > config.MODE_SWITCH_GRACE:
                    self._reset_toolbar_dwell()
                    return False
                return True
            return False
        self._tb_miss = None
        if button != self._tb_button:
            self._tb_button, self._tb_since, self._tb_done = button, now, False
        kind, value, _ = regionbar.buttons()[button]
        dwell = (config.REGION_TOGGLE_DWELL_SECONDS if kind == "toggle"
                 else config.REGION_CLOSE_DWELL_SECONDS)
        if self._tb_done:  # tek seferlik; parmak düğmeden çıkana kadar tekrarlama yok
            state.toolbar_hover, state.toolbar_progress = button, 0.0
            return True
        held = now - self._tb_since
        state.toolbar_hover = button
        state.toolbar_progress = min(held / dwell, 1.0)
        if held >= dwell and now - self._last_widget >= config.REGION_WIDGET_COOLDOWN:
            self._apply_widget(region, kind, value)
            self._last_widget = now
            self._tb_since, self._tb_done = now, True
            state.toolbar_fired = button
            state.toolbar_progress = 0.0
        return True

    def _stop_toolbar_dwell(self):
        self._reset_toolbar_dwell()

    def _reset_toolbar_dwell(self):
        self._tb_button, self._tb_miss, self._tb_done = None, None, False
        self.state.toolbar_hover = None
        self.state.toolbar_progress = 0.0

    def _apply_widget(self, region, kind, value):
        """Güç: odaktaki bölgeyi aç/kapa (odak kalır). X: yalnızca o bölgeyi siler. İkisi de U ile geri alınır."""
        state = self.state
        if kind == "toggle":
            self._push_undo()
            region.enabled = not region.enabled
            return
        if kind != "close":
            return
        self._push_undo()
        state.regions = [r for r in state.regions if r is not region]
        state.editing_region_id = None
        state.wheel_pick = None
        self._select(len(state.regions) - 1 if state.regions else None)
        self._stop_framing()
        self._stop_toolbar()

    def _update_hover(self, hands, now, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT)):
        """İşaret parmağı bir bölgede (veya boşlukta) sabit durursa Düzenleme Odağı değişir.

        - Parmağı kapsayan bölgelerden alanı en küçük olan hedeflenir.
        - Odak kilitlidir: başka bölgenin üstünden geçmek odağı değiştirmez; yalnızca orada
          REGION_SELECT_HOLD_SECONDS sabit kalmak değiştirir. Odaktayken boşlukta sabit
          kalmak odaktan çıkarır (boşlukta halka yalnızca odak varken çıkar).
        Halka dolarken True döner (dimmer beklemeli). frame_size: (genişlik, yükseklik);
        sabitlik toleransı kare genişliğine göre ölçeklenir.
        """
        state = self.state
        if self._candidate is not Gesture.DIMMER or len(hands) != 1:
            # Tek karelik algılama hatası sayacı sıfırlamasın.
            if len(hands) != 1 or self._diverged():
                self._stop_hover()
            return False

        tip = hands[0].points[INDEX_TIP]
        x, y = (float(v) for v in tip)
        region = self._region_at(x, y)
        editing = state.editing
        if region is None and editing is None:
            self._stop_hover()
            return False
        if region is editing and region is not None:
            self._stop_hover()  # zaten odaktaki bölgenin içinde: yapılacak bir şey yok
            return False

        tolerance = config.ROI_STILL_TOLERANCE * frame_size[0]
        moved = (region is not self._hover_region
                 or self._hover_anchor is None
                 or max(abs(x - self._hover_anchor[0]), abs(y - self._hover_anchor[1])) > tolerance)
        if moved:
            if self._hover_done and region is self._hover_region:
                return False  # seçildi; aynı bölgede parlaklık ayarlanırken el oynayabilir
            self._hover_region, self._hover_anchor, self._hover_since = region, (x, y), now
            self._hover_done = False
        if self._hover_done:
            return False

        held = now - self._hover_since
        if held < config.REGION_SELECT_HOLD_SECONDS:
            state.hover_point = (x, y)
            state.hover_progress = held / config.REGION_SELECT_HOLD_SECONDS
            state.hover_exit = region is None
            return True
        self._hover_done = True
        state.hover_point, state.hover_progress, state.hover_exit = None, 0.0, False
        if region is None:
            state.editing_region_id = None  # boşlukta sabit: odaktan çık
        else:
            self._focus(region)
            self._pickup = hands[0].pinch_ratio
        return False

    def _update_spot(self, gesture, hands):
        state = self.state
        opened = [h for h in hands if h.pose in OPEN_POSES]
        if gesture in (Gesture.OPEN_PAIR, Gesture.BUTTERFLY):
            state.spot_active = True
            # Bir el anlık kaybolursa son merkez ve yarıçap korunur.
            if len(opened) >= 2:
                first, second = opened[:2]
                state.spot_center = tuple(
                    (a + b) / 2 for a, b in zip(first.palm_center, second.palm_center)
                )
                state.spot_radius = two_hand_radius(first, second)
        elif gesture is Gesture.OPEN:
            state.spot_active = True
            hand = opened[0] if opened else (hands[0] if hands else None)
            state.spot_center = hand.palm_center if hand else None
            state.spot_radius = None
        else:
            self._stop_spot()

    def _update_wheel(self, hands, frame_size):
        """Bitişik elin avucunda tekerlek; diğer elin işaret ucu renk seçer."""
        state = self.state
        pointer = next((h for h in hands if h.pose is Gesture.DIMMER), None)
        if pointer is None:
            return
        palm = next(h for h in hands if h is not pointer)
        tip = pointer.points[INDEX_TIP]
        if self._smooth_tip is not None:
            tip = self._smooth_tip + config.EMA_POINTER * (tip - self._smooth_tip)
        self._smooth_tip = tip

        radius = config.WHEEL_RADIUS
        target = (palm.points[WRIST] + palm.points[MIDDLE_MCP]) / 2
        target = np.clip(target, radius, np.subtract(frame_size, radius + 1))
        center = state.wheel_center
        if center is None:
            center = target
        elif np.linalg.norm(np.subtract(tip, center)) > radius:
            # İşaret ucu tekerleğin içindeyken tekerlek yerinden oynamaz.
            center = np.add(center, config.EMA_POINTER * np.subtract(target, center))
        state.wheel_center = tuple(float(v) for v in center)

        dx, dy = (float(v) for v in np.subtract(tip, state.wheel_center))
        rgb = colorwheel.pick(dx, dy)
        if rgb:
            self._push_undo("wheel")
            (state.selected or state).custom_rgb = rgb
            state.wheel_pick = (dx, dy)

    def _select_roi(self, hands, frame_size, now):
        state = self.state
        if self._roi_done:
            return
        width, height = frame_size
        points = np.array([hand.pinch_point for hand in hands], np.float32)
        if np.linalg.norm(points[0] - points[1]) < config.ROI_MIN_SIZE_RATIO * width:
            # Kıskaçları birleşik tutmak tüm bölgeleri siler.
            since = now if self._close_since is None else self._close_since
            self._stop_framing()
            self._close_since = since
            held = now - since
            if held >= config.CLEAR_ALL_HOLD_SECONDS:
                self.clear_rois()
                self._roi_done = True
            elif held >= config.CLEAR_ALL_GRACE_SECONDS and state.regions:
                # Yakın başlayan normal çizimde ilk anlarda hiçbir uyarı/silme yok; sonra kırmızı halka.
                state.clear_point = tuple(float(v) for v in points.mean(axis=0))
                state.clear_progress = ((held - config.CLEAR_ALL_GRACE_SECONDS)
                                        / (config.CLEAR_ALL_HOLD_SECONDS - config.CLEAR_ALL_GRACE_SECONDS))
            return
        self._close_since = None
        state.clear_point, state.clear_progress = None, 0.0

        points = np.clip(points, 0, (width - 1, height - 1))
        corners = np.concatenate((points.min(axis=0), points.max(axis=0)))
        if self._smooth_rect is not None:
            corners = self._smooth_rect + config.EMA_POINTER * (corners - self._smooth_rect)
        self._smooth_rect = corners
        rect = tuple(int(round(v)) for v in corners.tolist())
        x1, y1, x2, y2 = rect
        state.framing_roi = rect
        if (x2 - x1 < config.ROI_MIN_SIZE_RATIO * width
                or y2 - y1 < config.ROI_MIN_SIZE_RATIO * height):
            self._anchor, state.framing_progress = None, 0.0
            return

        tolerance = config.ROI_STILL_TOLERANCE * width
        if self._anchor is None or max(abs(a - b) for a, b in zip(rect, self._anchor)) > tolerance:
            self._anchor, self._anchor_since = rect, now
        held = now - self._anchor_since
        state.framing_progress = min(held / config.ROI_HOLD_SECONDS, 1.0)
        if held >= config.ROI_HOLD_SECONDS:
            self._add_region(self._anchor)
            self._stop_framing()
            self._roi_done = True

    def _reset_debounce(self):
        self._candidate, self._count = Gesture.NONE, 0
        self._run_since = self._clock()
        self._samples.clear()

    def _diverged(self):
        """Ham hareket GLITCH_SECONDS'tan uzun süredir kararlı hareketten farklıysa True (zaman bazlı)."""
        return self._clock() - self._run_since >= config.GLITCH_SECONDS

    def _debounce(self, gesture):
        """Zaman bazlı kayan pencere çoğunluk oyu: kare hızından bağımsız, tek karelik titreme sayacı sıfırlamaz."""
        now = self._clock()
        if gesture is self._candidate:
            self._count += 1
        else:
            self._candidate, self._count, self._run_since = gesture, 1, now
        samples = self._samples
        samples.append((now, gesture))
        while samples and now - samples[0][0] > config.DEBOUNCE_WINDOW_SECONDS:
            samples.popleft()
        if len(samples) < config.DEBOUNCE_MIN_SAMPLES:
            return
        winner, votes = Counter(g for _, g in samples).most_common(1)[0]
        if votes >= config.DEBOUNCE_MIN_SHARE * len(samples) and winner is not self.state.gesture:
            self.state.gesture = winner
            self._fired = False

    def _trigger(self, gesture):
        now = self._clock()
        if self._fired or now - self._last_trigger < config.COOLDOWN_SECONDS:
            return
        if self.state.lights_off:
            return
        self.cycle_mode()
        self._fired = True
        self._last_trigger = now


class LatestFrameWorker:
    """process() işlevini ayrı iş parçacığında, her zaman en yeni kareyle çalıştırır.

    Görüntü döngüsü sonucu beklemez; el algılama yavaşlasa da önizleme ve yayın akar.
    """

    def __init__(self, process):
        self._process = process
        self._ready = threading.Condition()
        self._frame = None
        self._result = None
        self._error = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame):
        """Bekleyen eski kare varsa yerine bunu koyar. Kare sonradan değiştirilmemeli."""
        with self._ready:
            self._frame = frame
            self._ready.notify()

    def poll(self):
        """Yeni sonuç varsa döndürür, yoksa None."""
        with self._ready:
            if self._error is not None:
                raise self._error
            result, self._result = self._result, None
            return result

    def close(self):
        with self._ready:
            self._closed = True
            self._ready.notify()
        self._thread.join()

    def _run(self):
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._closed or self._frame is not None)
                if self._closed:
                    return
                frame, self._frame = self._frame, None
            try:
                result = self._process(frame)
            except Exception as error:  # ana döngüye taşınır
                with self._ready:
                    self._error = error
                return
            with self._ready:
                self._result = result


_LOW_LIGHT_STEPS = 10  # gamma tabloları faktörün 0.1'lik adımları için önceden hesaplanır


def _make_hands(tracking_confidence, max_hands):
    return mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=max_hands,
        model_complexity=config.HAND_MODEL_COMPLEXITY,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=tracking_confidence,
    )


class HandTrackBook:
    """Avuç merkezlerini kareler arası en yakın komşuyla kısa süreli kimliklere bağlar.

    Her kimlik için son ORB_VELOCITY_FRAMES karenin yumuşatılmış hızı (piksel/sn)
    hesaplanır. Algılama iş parçacığından çağrılır; zaman damgası dışarıdan verilir.
    """

    def __init__(self):
        self._tracks = {}  # kimlik -> {"last": zaman, "history": deque[(zaman, x, y)], ...}
        self._filters = {}  # kimlik -> OneEuroFilter2D
        self._next_id = 1

    def update(self, hands, now):
        """hands'in hand_id ve velocity alanlarını doldurur; aynı listeyi döndürür."""
        for track_id in [k for k, t in self._tracks.items() if now - t["last"] > config.ORB_TRACK_TTL]:
            del self._tracks[track_id]
        for track_id in [k for k, f in self._filters.items()
                         if now - f._t > config.ONE_EURO_RESET_SECONDS or k not in self._tracks and
                         now - f._t > config.ORB_TRACK_TTL]:
            del self._filters[track_id]
        centers = [hand.center for hand in hands]
        pairs = []
        for track_id, track in self._tracks.items():
            _, tx, ty = track["history"][-1]
            for index, (x, y) in enumerate(centers):
                gap = ((x - tx) ** 2 + (y - ty) ** 2) ** 0.5
                if gap <= config.ORB_TRACK_GATE:
                    pairs.append((gap, track_id, index))
        taken_tracks, taken_hands = set(), set()
        for _, track_id, index in sorted(pairs):  # önce en yakın çift
            if track_id in taken_tracks or index in taken_hands:
                continue
            taken_tracks.add(track_id)
            taken_hands.add(index)
            self._record(track_id, hands[index], centers[index], now)
        for index, hand in enumerate(hands):
            if index not in taken_hands:
                track_id = self._next_id
                self._next_id += 1
                self._tracks[track_id] = {
                    "last": now, "history": deque(maxlen=config.ORB_VELOCITY_FRAMES)
                }
                self._record(track_id, hand, centers[index], now)
        for index, hand in enumerate(hands):
            hands[index] = self._stabilize(hand, now)
        return hands

    def _stabilize(self, hand, now):
        """Filtrelenmiş noktalar, oylanmış sağ/sol etiketi ve parmak histerezisiyle elin durumunu yeniler.

        hand_id ve velocity ham avuç merkezinden zaten hesaplandı (fırlatma hızı sönümlenmez).
        """
        track_id = hand.hand_id
        track = self._tracks[track_id]
        points = self._filters.setdefault(track_id, OneEuroFilter2D())(hand.points, now)
        labels = track.setdefault("labels", deque(maxlen=config.HANDEDNESS_VOTE))
        if hand.handedness:
            labels.append(hand.handedness)
        side = hand.handedness
        if labels:
            counts = Counter(labels)
            top = max(counts.values())
            side = next(label for label in reversed(labels) if counts[label] == top)
        stable = analyze_hand(points, side, track.get("fingers"))
        if stable is None:
            return hand
        track["fingers"] = stable.fingers[1:]
        stable.hand_id, stable.velocity = hand.hand_id, hand.velocity
        return stable

    def _record(self, track_id, hand, center, now):
        track = self._tracks[track_id]
        track["last"] = now
        history = track["history"]
        history.append((now, *center))
        hand.hand_id = track_id
        hand.velocity = self._velocity(history)

    @staticmethod
    def _velocity(history):
        """Ardışık çiftlerin hızlarının, yeniye doğru artan ağırlıklı ortalaması."""
        total_x = total_y = weight_sum = 0.0
        for weight, (a, b) in enumerate(zip(history, list(history)[1:]), start=1):
            dt = b[0] - a[0]
            if dt <= 1e-4:
                continue
            total_x += weight * (b[1] - a[1]) / dt
            total_y += weight * (b[2] - a[2]) / dt
            weight_sum += weight
        if weight_sum == 0.0:
            return (0.0, 0.0)
        return (total_x / weight_sum, total_y / weight_sum)


class HandTracker:
    def __init__(self):
        self._hands = {}  # (loş model mi, geniş mi) -> Hands; ilk gerektiğinde kurulur
        self._use_dim = False
        # Ana döngü her kare günceller; algılama iş parçacığı okur (atamalar atomiktir).
        self.low_light_factor = 0.0
        self.wide = False  # True: ORB_MAX_HANDS el (ışık paslaşma, iki kişi)
        self.book = HandTrackBook()
        self.recorder = None  # LandmarkRecorder; aktifken ham landmark akışı kaydedilir
        self._gamma_luts = [
            self._gamma_lut(1.0 - (1.0 - config.LOW_LIGHT_GAMMA) * step / _LOW_LIGHT_STEPS)
            for step in range(_LOW_LIGHT_STEPS + 1)
        ]
        self._clahe = cv2.createCLAHE(
            clipLimit=config.LOW_LIGHT_CLAHE_CLIP, tileGridSize=config.LOW_LIGHT_CLAHE_GRID
        )

    @staticmethod
    def _gamma_lut(gamma):
        levels = np.arange(256, dtype=np.float32) / 255.0
        return np.round(np.power(levels, gamma) * 255.0).astype(np.uint8)

    def enhance(self, small_bgr, factor):
        """Yalnızca algılama kopyası: gamma LUT, gürültü bastırma, LAB L kanalında hafif CLAHE.

        Gamma ve CLAHE sensör gürültüsünü de büyüttüğü için önce hafif bulanıklaştırılır;
        CLAHE sonucu özgün L ile karıştırılır ("hafif"). Yeni dizi döndürür.
        """
        step = min(_LOW_LIGHT_STEPS, max(1, round(factor * _LOW_LIGHT_STEPS)))
        lifted = cv2.LUT(small_bgr, self._gamma_luts[step])
        if factor >= config.LOW_LIGHT_OFF:
            kernel = config.LOW_LIGHT_DENOISE_KERNEL
            lifted = cv2.GaussianBlur(lifted, (kernel, kernel), 0)
        lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
        lightness = lab[:, :, 0]
        mix = config.LOW_LIGHT_CLAHE_MIX
        lab[:, :, 0] = cv2.addWeighted(self._clahe.apply(lightness), mix, lightness, 1.0 - mix, 0.0)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _model(self, factor):
        """Karanlıkta takip güven eşiği gevşek model; geçişte titremesin diye histerezis var."""
        if factor > config.LOW_LIGHT_ON:
            self._use_dim = True
        elif factor < config.LOW_LIGHT_OFF:
            self._use_dim = False
        wide = self.wide
        key = (self._use_dim, wide)
        if key not in self._hands:
            confidence = (config.LOW_LIGHT_TRACKING_CONFIDENCE if self._use_dim
                          else config.MIN_TRACKING_CONFIDENCE)
            self._hands[key] = _make_hands(
                confidence, config.ORB_MAX_HANDS if wide else config.MAX_NUM_HANDS
            )
        return self._hands[key]

    def process(self, frame_bgr):
        """BGR karedeki elleri HandState listesi olarak döndürür (yoksa boş).

        Algılama küçültülmüş kopyada yapılır; noktalar verilen karenin pikselidir.
        Düşük ışık faktörü > 0 iken kopyaya gamma + CLAHE uygulanır.
        """
        factor = self.low_light_factor
        height, width = frame_bgr.shape[:2]
        if width > config.DETECT_WIDTH:
            size = (config.DETECT_WIDTH, round(height * config.DETECT_WIDTH / width))
            frame_bgr = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
        if factor > 0.0:
            frame_bgr = self.enhance(frame_bgr, factor)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._model(factor).process(rgb)

        raw = []
        sides = result.multi_handedness or ()
        for index, landmarks in enumerate(result.multi_hand_landmarks or ()):
            # Piksele çevirme, 16:9 en-boy oranının mesafeleri bozmasını önler.
            points = np.array(
                [(lm.x * width, lm.y * height) for lm in landmarks.landmark],
                dtype=np.float32,
            )
            side = sides[index].classification[0].label if index < len(sides) else None
            raw.append((side, points))
        now = time.perf_counter()
        recorder = self.recorder
        if recorder is not None:
            recorder.add(now, raw, (width, height))  # yalnızca bellekte liste ekler
        return self.book.update(hands_from_landmarks(raw), now)

    @staticmethod
    def draw(frame, hand):
        """El iskeletini karenin üzerine çizer."""
        pixels = hand.points.astype(int).tolist()
        for start, end in mp.solutions.hands.HAND_CONNECTIONS:
            cv2.line(frame, pixels[start], pixels[end], (255, 255, 255), round(2 * config.UI_SCALE))
        for point in pixels:
            cv2.circle(frame, point, round(4 * config.UI_SCALE), (0, 200, 255), -1)

    def close(self):
        for model in self._hands.values():
            model.close()


class PersonSegmenter:
    """1/4 çözünürlükte yumuşatılmış kişi maskesi üretir (float32, 0..1)."""

    def __init__(self, interval=None):
        self._interval = config.SEGMENTATION_INTERVAL if interval is None else interval
        self._model = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=config.SEGMENTATION_MODEL
        )
        self._previous = None
        self._frames = 0

    def process(self, frame_bgr):
        # Maske, ışık motorunun beklediği gibi karenin 1/MASK_SCALE boyutundadır.
        size = (frame_bgr.shape[1] // config.MASK_SCALE, frame_bgr.shape[0] // config.MASK_SCALE)
        if self._previous is not None and self._previous.shape != size[::-1]:
            self._previous = None
        self._frames += 1
        if self._previous is not None and (self._frames - 1) % self._interval:
            return self._previous
        small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        raw = self._model.process(rgb).segmentation_mask

        # Kararsız olasılıkları sıkıştır, smoothstep ile yumuşak kenar bırak.
        mask = np.clip((raw - config.MASK_LOW) / (config.MASK_HIGH - config.MASK_LOW), 0.0, 1.0)
        mask = mask * mask * (3.0 - 2.0 * mask)
        mask = mask.astype(np.float32)
        if config.MASK_ERODE:
            mask = cv2.erode(mask, None, iterations=config.MASK_ERODE)
        mask = cv2.GaussianBlur(mask, (config.MASK_BLUR, config.MASK_BLUR), 0)

        if self._previous is not None:
            mask = cv2.addWeighted(
                mask, config.MASK_EMA, self._previous, 1.0 - config.MASK_EMA, 0.0
            )
        self._previous = mask
        return mask

    def close(self):
        self._model.close()


class AsyncPersonSegmenter:
    """Segmentasyonu ayrı iş parçacığında, 1/MASK_SCALE (320x180) girişle çalıştırır.

    process() beklemez: kareyi iş parçacığına bırakır ve elindeki en son maskeyi döndürür
    (ilk sonuç gelene kadar None; ışık motoru bunu "kişi bilinmiyor" sayar). Maske
    ışık motorunda tam kareye cv2.resize ile pürüzsüz büyütülür.
    """

    def __init__(self):
        self._inner = PersonSegmenter(interval=config.SEGMENTATION_ASYNC_INTERVAL)
        self._worker = LatestFrameWorker(self._inner.process)
        self.mask = None

    def process(self, frame_bgr):
        self._worker.submit(frame_bgr)
        fresh = self._worker.poll()
        if fresh is not None:
            self.mask = fresh
        return self.mask

    def close(self):
        self._worker.close()
        self._inner.close()
