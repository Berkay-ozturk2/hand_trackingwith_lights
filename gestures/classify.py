"""El landmark analizi, tek/iki el poz sınıflandırması ve hareket kombinasyonları (saf domain; cv2/mp yok)."""

from dataclasses import dataclass
from enum import Enum

import numpy as np

import config

WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
PINKY_MCP = 17
PALM_POINTS = [0, 5, 9, 13, 17]  # bilek + parmak kökleri: avuç merkezi için
# (PIP, TIP) çiftleri: işaret, orta, yüzük, serçe
FINGER_JOINTS = ((6, 8), (10, 12), (14, 16), (18, 20))
NEIGHBOR_TIPS = ((8, 12), (12, 16), (16, 20))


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
    # Tek el
    OK_SIGN = "ok_sign"
    THREE = "three"  # işaret+orta+yüzük açık, serçe kapalı: mod geçişi


OPEN_POSES = (Gesture.OPEN, Gesture.TOGETHER)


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
    thumb_middle_ratio: float = 0.0  # başparmak ucu - orta parmak ucu / el boyu (ham nokta: şıklatma ölçüsü)
    snap_armed: bool = False  # başparmak ile orta parmak yakın zamanda temas etti, şıklatma bekleniyor
    snapped: bool = False  # parmak bu algılamada şıklatıldı (tek seferlik)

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


def _point_dist(points, a, b):
    return float(np.linalg.norm(points[a] - points[b]))


def _ok_fingers_upright(points, reference):
    """OK işaretinde orta, yüzük ve serçe parmakların tam açık ve dik olduğunu doğrular."""
    axis = points[MIDDLE_MCP] - points[WRIST]
    for mcp, tip in ((9, 12), (13, 16), (17, 20)):
        tip_reach = _point_dist(points, WRIST, tip) / max(_point_dist(points, WRIST, mcp), 1e-6)
        direction = points[tip] - points[mcp]
        norm = float(np.linalg.norm(direction)) * reference
        upright = norm > 1e-6 and float(np.dot(direction, axis)) / norm > config.OK_SIGN_UPRIGHT_COS
        if not (tip_reach > config.OK_SIGN_REACH and upright):
            return False
    return True


def analyze_hand(points, handedness=None, prev_fingers=None):
    """21 piksel noktasından HandState üretir; el boyutu sıfırsa None döner.

    prev_fingers: aynı elin önceki karedeki (işaret, orta, yüzük, serçe) durumu. Verilirse
    çift eşikli histerezis uygulanır: kapalı parmak FINGER_OPEN_MARGIN üstünde açılır, açık
    parmak FINGER_CLOSE_MARGIN altında kapanır. Verilmezse tek eşik (FINGER_EXTEND_MARGIN).
    """
    reference = _point_dist(points, WRIST, MIDDLE_MCP)
    if reference < 1e-6:
        return None

    thumb_splay = _point_dist(points, THUMB_TIP, INDEX_MCP) / reference
    thumb = (
        (_point_dist(points, THUMB_TIP, PINKY_MCP) - _point_dist(points, THUMB_IP, PINKY_MCP)) / reference
        > config.THUMB_EXTEND_MARGIN
        and thumb_splay > config.THUMB_MIN_SPREAD
    )
    reach = [(_point_dist(points, WRIST, tip) - _point_dist(points, WRIST, pip)) / reference
             for pip, tip in FINGER_JOINTS]
    if prev_fingers is None:
        others = tuple(r > config.FINGER_EXTEND_MARGIN for r in reach)
    else:
        others = tuple(
            r > (config.FINGER_CLOSE_MARGIN if was_open else config.FINGER_OPEN_MARGIN)
            for r, was_open in zip(reach, prev_fingers)
        )
    fingers = (thumb, *others)
    pinch_ratio = _point_dist(points, THUMB_TIP, INDEX_TIP) / reference
    is_pinching = (
        pinch_ratio < config.PINCH_SELECT_THRESHOLD
        and _point_dist(points, WRIST, INDEX_TIP) / reference > config.PINCH_INDEX_REACH
    )
    extended = all(others)
    five_splayed = (
        all(fingers)
        and thumb_splay > config.FIVE_THUMB_SPLAY_MIN
        and pinch_ratio > config.OK_SIGN_MAX_PINCH
    )
    gap = sum(_point_dist(points, a, b) for a, b in NEIGHBOR_TIPS) / len(NEIGHBOR_TIPS) / reference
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
        is_ok_sign=(pinch_ratio < config.OK_SIGN_MAX_PINCH and all(others[1:])
                    and _ok_fingers_upright(points, reference)),
        is_five_splayed=five_splayed,
        reach=tuple(float(r) for r in reach),
        thumb_splay=thumb_splay,
        thumb_middle_ratio=_point_dist(points, THUMB_TIP, MIDDLE_TIP) / reference,
    )


def hands_from_landmarks(raw):
    """[(sağ/sol etiketi, (21, 2) piksel noktaları)] -> HandState listesi (canlı ve kayıttan oynatma ortak)."""
    hands = []
    for side, points in raw:
        hand = analyze_hand(np.asarray(points, dtype=np.float32), side)
        if hand:
            hands.append(hand)
    return hands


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


def _sticky_wheel(hands):
    """Histerezis: tekerlek zaten açıkken avuç elinin 1-2 karelik kararsızlığı tekerleği kapatmaz."""
    for pointer, palm in ((0, 1), (1, 0)):
        if (hands[pointer].pose in (Gesture.DIMMER, Gesture.VICTORY)
                and not hands[palm].is_pinching
                and hands[palm].pose is not Gesture.THREE
                and hands[palm].finger_count >= config.WHEEL_STICKY_FINGERS):
            return True
    return False


def combine(hands, wheel_active=False):
    """Karedeki ellerin tamamından tek bir hareket etiketi çıkarır.

    İki el varken yalnızca iki el komutları (ve Shaka) geçerlidir. wheel_active: renk tekeri
    şu an açık (kapanması için açılmasından daha gevşek koşul aranır).
    """
    hands = hands[:2]
    poses = [hand.pose for hand in hands]
    if len(hands) < 2:
        pose = poses[0] if poses else Gesture.NONE
        return Gesture.OPEN if pose is Gesture.TOGETHER else pose

    if all(hand.is_pinching for hand in hands):
        return Gesture.PINCH_PAIR
    if all(pose is Gesture.VICTORY for pose in poses):
        return Gesture.VICTORY_PAIR
    if all(pose in OPEN_POSES for pose in poses):
        return Gesture.OPEN_PAIR
    if Gesture.DIMMER in poses and hands[1 - poses.index(Gesture.DIMMER)].pose in OPEN_POSES:
        return Gesture.COLOR_WHEEL  # bitişik de açık da avuç tekerlek taşır
    if wheel_active and _sticky_wheel(hands):
        return Gesture.COLOR_WHEEL
    if Gesture.SHAKA in poses and not any(h.is_pinching for h in hands):
        return Gesture.SHAKA  # iki elde en düşük öncelik; kilit için ayrıca uzun tutma gerekir
    return Gesture.NONE


def is_butterfly(hands, poses):
    """İki elde dört parmak açık, avuçlar kameraya dönük, başparmak uçları birbirine yakın.

    Yalnızca ORB_PASS kullanır (effects/orb.py); LIGHTING'de iki açık el OPEN_PAIR'dir.
    """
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
