"""Sinyal yumuşatma (One Euro filtresi), kareler arası el takibi ve parmak şıklatma algılama."""

from collections import Counter, deque

import numpy as np

import config
from gestures.classify import Gesture, analyze_hand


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
        # Hızı 720p ölçeğine normalize et: 1080p'de kesim frekansı yapay olarak 1.5x artmasın.
        speed = np.hypot(self._dx[:, 0], self._dx[:, 1])[:, None] / config.UI_SCALE
        alpha = self._alpha(config.ONE_EURO_MIN_CUTOFF + config.ONE_EURO_BETA * speed, dt)
        self._x = (self._x + alpha * (points - self._x)).astype(np.float32)
        self._t = t
        return self._x.copy()


def keep_snaps(old, new):
    """LatestFrameWorker birleştiricisi: ana döngünün göremediği tek karelik şıklatmayı yeni sonuca taşır."""
    missed = {hand.hand_id for hand in old if hand.snapped}
    for hand in new:
        hand.snapped = hand.snapped or hand.hand_id in missed
    return new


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
        self._prune_expired(now)
        centers = [hand.center for hand in hands]
        taken_hands = self._match_tracks(hands, centers, now)
        for index, hand in enumerate(hands):
            if index not in taken_hands:
                track_id = self._next_id
                self._next_id += 1
                self._tracks[track_id] = {
                    "last": now,
                    "history": deque(maxlen=config.ORB_VELOCITY_FRAMES),
                }
                self._record(track_id, hand, centers[index], now)
        for index, hand in enumerate(hands):
            hands[index] = self._stabilize(hand, now)
        return hands

    def _prune_expired(self, now):
        for track_id in [k for k, t in self._tracks.items() if now - t["last"] > config.ORB_TRACK_TTL]:
            del self._tracks[track_id]
        for track_id in [
            k for k, f in self._filters.items()
            if now - f._t > config.ONE_EURO_RESET_SECONDS
            or (k not in self._tracks and now - f._t > config.ORB_TRACK_TTL)
        ]:
            del self._filters[track_id]

    def _match_tracks(self, hands, centers, now):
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
        return taken_hands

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
        # Şıklatma ham noktalardan ölçülür: filtre ani ayrılmayı birkaç kareye yayıp ezebilir.
        stable.thumb_middle_ratio = hand.thumb_middle_ratio
        stable.snapped = self._snap(track, hand, now)
        stable.snap_armed = bool(track["contacts"])
        return stable

    @staticmethod
    def _snap(track, hand, now):
        """Parmak şıklatma: başparmak-orta parmak teması, ardından hızlı ayrılma ve orta parmağın kıvrılması.

        Temas örnekleri SNAP_WINDOW_SECONDS boyunca saklanır. En yakın temastan bu yana açılma bu süreye
        sığmazsa (yavaş hareket) ölçü hep son temaslara göre kalır ve tetiklenmez.
        """
        contacts = track.setdefault("contacts", deque())  # (zaman, 4-12 oranı, orta parmak uzanması)
        while contacts and now - contacts[0][0] > config.SNAP_WINDOW_SECONDS:
            contacts.popleft()
        ratio, middle = hand.thumb_middle_ratio, hand.reach[1]
        if (ratio <= config.SNAP_CONTACT_MAX and ratio <= hand.pinch_ratio + 0.08
                and not hand.is_ok_sign and hand.pose is not Gesture.FIST):
            contacts.append((now, ratio, middle))
        if not contacts or contacts[-1][0] - contacts[0][0] < config.SNAP_CONTACT_SECONDS:
            return False
        _, closest, reach = min(contacts, key=lambda contact: contact[1])
        drop = reach - middle
        curled = drop >= config.SNAP_MIDDLE_DROP or (
            middle < config.FINGER_CLOSE_MARGIN and drop >= config.SNAP_MIDDLE_MOVED)
        if ratio - closest < config.SNAP_RELEASE_DELTA or not curled:
            return False
        contacts.clear()  # bekleme süresine takılan şıklatma sonradan tetiklenmesin
        if now - track.get("snap_at", float("-inf")) < config.SNAP_COOLDOWN_SECONDS:
            return False
        track["snap_at"] = now
        return True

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
