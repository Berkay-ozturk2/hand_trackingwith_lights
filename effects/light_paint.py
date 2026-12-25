"""Işıkla çizim: işaret parmağının ucu havada parlayan neon izler bırakır (W tuşu).

FADE'de izler birkaç saniyede söner, HOLD'da silinene kadar kalır. Çizim yalnızca izleri çevreleyen
kutuda yapılır; biten HOLD çizgileri bir kez hesaplanıp önbellekten eklenir.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

import config
from detector import Gesture

from .common import TAU, add_light, draw_disc, draw_polyline, neon_light, theme_color

_INDEX_TIP = 8
_GLOW_SCALE = 2  # hale katmanı 1/2 çözünürlükte
_FADE_STEPS = 16  # sönme bu kadar parlaklık kademesiyle çizilir
_WHITE = np.array((255, 250, 240), np.float32)  # (B, G, R) beyaz-sıcak


def _ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smooth(points):
    """Chaikin köşe yumuşatma; uçlar yerinde kalır, bütün sütunlar birlikte ara değerlenir."""
    for _ in range(2):
        if len(points) < 3:
            break
        a, b = points[:-1], points[1:]
        middle = np.empty((2 * len(a), points.shape[1]))
        middle[0::2], middle[1::2] = 0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b
        points = np.concatenate((points[:1], middle, points[-1:]))
    return points


@dataclass
class Stroke:
    """Kalem kalkana kadar süren tek çizgi."""

    color: np.ndarray  # (B, G, R)
    points: list = field(default_factory=list)  # (x, y, kalınlık, doğuş anı)
    length: float = 0.0  # piksel; sönen noktalar da sayılır

    @property
    def visible(self):
        """Poz geçişinde oluşan minik parçalar çizgi sayılmaz."""
        return self.length >= config.PAINT_MIN_LENGTH


class LightPaintSystem:
    """Her karede update(), ışık motorundan sonra draw() çağrılır. Mod: ControlState.paint_mode."""

    def __init__(self, seed=5):
        self.strokes = []  # eskiden yeniye
        self.flash = 0.0  # vuruş parlaması, 0..1
        self._rng = np.random.default_rng(seed)
        self._mode = "OFF"
        self._current = None  # çizilmekte olan çizgi; None: kalem kalkık
        self._hand = None  # kalemi tutan elin kimliği
        self._tip = None  # parmak ucunun son ham yeri (sıçrama denetimi)
        self._pen = np.zeros(2)  # yumuşatılmış kalem ucu
        self._width = 0.0
        self._last_time = 0.0  # son noktanın eklendiği an
        self._time = 0.0
        self._fade_clock = 0.0  # yalnızca FADE'de ilerler: HOLD'a geçince izler olduğu gibi donar
        self._palette = 0
        self._beat_seen = None
        self._rays = np.zeros((5, 2))  # uçtaki kıvılcımın (açı, boy) ışınları
        self._version = 0  # biten çizgiler değişince artar
        self._cache = None  # (anahtar, biten HOLD çizgilerinin hazır katmanı)

    @property
    def has_strokes(self):
        return any(stroke.visible for stroke in self.strokes)

    @property
    def drawing(self):
        return self._current is not None

    def clear(self):
        """X: bütün çizgileri siler."""
        self.strokes.clear()
        self._current = None
        self._version += 1

    def undo_stroke(self):
        """U: son görünür çizgiyi siler; çizgi yoksa False."""
        for index in range(len(self.strokes) - 1, -1, -1):
            if self.strokes[index].visible:
                if self.strokes[index] is self._current:
                    self._current = None
                del self.strokes[index]
                self._version += 1
                return True
        return False

    # ---- Kalem ----

    def update(self, dt, control, hands, audio=None):
        """Kalemi ve sönmeyi bir adım ilerletir. hands: HandState listesi, audio: AudioState ya da None."""
        dt = min(max(dt, 0.0), 0.1)
        self._time += dt
        self._update_beat(dt, audio)
        self._mode = control.paint_mode
        if self._mode == "OFF":
            if self.strokes:
                self.clear()
            self._current = None
            return
        if self._mode == "FADE":
            self._fade_clock += dt
            self._expire()
        hand = self._pick(hands) if control.painting else None
        if hand is None:
            self._lift()
            return
        tip = hand.points[_INDEX_TIP].astype(np.float64)
        if self._current is not None and np.hypot(*(tip - self._tip)) > config.PAINT_MAX_JUMP:
            self._lift()  # algılama sıçraması: iki nokta çizgiyle birleşmez
        self._tip = tip
        if self._current is None:
            self._start(control, hand, tip)
        self._pen = self._pen + (tip - self._pen) * (1.0 - math.exp(-dt / config.PAINT_SMOOTH_TAU))
        self._extend()
        self._rays = np.stack((self._rng.uniform(0.0, TAU, 5), self._rng.uniform(0.4, 1.0, 5)), axis=1)

    def _pick(self, hands):
        """İşaret parmağı uzanmış el; çizen el çizdikçe başka el kalemi almaz."""
        pens = [hand for hand in hands if hand.pose is Gesture.DIMMER]
        if self._current is not None:
            same = next((hand for hand in pens if hand.hand_id == self._hand), None)
            if same is not None:
                return same
            self._lift()
        return pens[0] if pens else None

    def _start(self, control, hand, tip):
        theme = theme_color(control)
        color = theme if theme is not None else config.PAINT_COLORS[self._palette % len(config.PAINT_COLORS)]
        self._current = Stroke(np.array(color, np.float32))
        self.strokes.append(self._current)
        self._hand, self._pen = hand.hand_id, tip.copy()
        self._width = 0.5 * (config.PAINT_WIDTH_SLOW + config.PAINT_WIDTH_FAST)
        self._append()
        self._trim()

    def _extend(self):
        """Kalem yeterince ilerlediyse nokta ekler; hızlı savuruşta çizgi incelir."""
        stroke = self._current
        # Uzun duraklamada FADE bütün noktaları silmiş olabilir.
        step = float(np.hypot(*(self._pen - stroke.points[-1][:2]))) if stroke.points else math.inf
        if step < config.PAINT_MIN_STEP:
            return
        if stroke.points:
            speed = step / max(self._time - self._last_time, 1e-3)
            goal = config.PAINT_WIDTH_SLOW + (config.PAINT_WIDTH_FAST - config.PAINT_WIDTH_SLOW) * float(
                _ease(speed / config.PAINT_FAST_SPEED))
            self._width += 0.35 * (goal - self._width)
            stroke.length += step
        self._append()
        self._trim()

    def _append(self):
        self._current.points.append((*self._pen, self._width, self._fade_clock))
        self._last_time = self._time

    def _lift(self):
        """Kalemi kaldırır; görünmeyecek kadar kısa parça atılır."""
        stroke, self._current = self._current, None
        if stroke is None:
            return
        self._version += 1
        if stroke.visible:
            self._palette += 1
        else:
            self.strokes = [s for s in self.strokes if s is not stroke]

    def _trim(self):
        """Sınır aşılınca en eski çizgi, tek çizgi varsa onun en eski noktaları silinir."""
        while (len(self.strokes) > config.PAINT_MAX_STROKES
               or sum(len(s.points) for s in self.strokes) > config.PAINT_MAX_POINTS):
            if self.strokes[0] is self._current:
                del self._current.points[0]
            else:
                del self.strokes[0]
                self._version += 1

    def _expire(self):
        oldest = self._fade_clock - config.PAINT_FADE_SECONDS
        for stroke in self.strokes:
            dead = sum(point[3] < oldest for point in stroke.points)
            del stroke.points[:dead]
        self.strokes = [s for s in self.strokes if s.points or s is self._current]

    def _update_beat(self, dt, audio):
        self.flash *= math.exp(-dt / config.PAINT_FLASH_TAU)
        if audio is None or not audio.available:
            self._beat_seen = None
            return
        if self._beat_seen is not None and audio.beat_id != self._beat_seen:
            self.flash = 1.0
        self._beat_seen = audio.beat_id

    # ---- Çizim ----

    def draw(self, frame):
        """İzleri kareye yerinde, yalnızca çevrelerindeki kutuda ışık olarak ekler."""
        if self._mode == "OFF" or not self.strokes:
            return
        shape = frame.shape[:2]
        if self._mode == "HOLD":  # biten çizgiler değişmez: önbellekten; yalnızca süren çizgi yeniden çizilir
            key = (self._version, shape)
            if self._cache is None or self._cache[0] != key:
                self._cache = (key, self._render([s for s in self.strokes if s is not self._current], shape))
            live = [self._current] if self._current is not None else []
            layers = (self._cache[1], self._render(live, shape))
        else:
            layers = (self._render(self.strokes, shape),)
        gain = 1.0 + config.PAINT_BEAT_GAIN * self.flash
        for layer in layers:
            if layer is None:
                continue
            (x1, y1, x2, y2), light, keep = layer
            if gain > 1.01:
                light = cv2.convertScaleAbs(light, alpha=gain)
            add_light(frame[y1:y2, x1:x2], light, keep)

    def _path(self, stroke):
        """Çizginin yumuşatılmış (x, y, kalınlık, parlaklık) noktaları; tek noktaysa None."""
        rows = list(stroke.points)
        live = stroke is self._current
        if live:  # çizgi kalemin ucuna kadar uzanır
            rows.append((*self._pen, self._width, self._fade_clock))
        if len(rows) < 2:
            return None
        points = _smooth(np.array(rows, np.float64))
        along = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))))
        ends = along if live else np.minimum(along, along[-1] - along)
        points[:, 2] *= 0.35 + 0.65 * np.minimum(ends / config.PAINT_TAPER, 1.0)  # uçlar fırça gibi incelir
        age = (self._fade_clock - points[:, 3]) / config.PAINT_FADE_SECONDS
        points[:, 3] = 1.0 - _ease((age - config.PAINT_FADE_START) / (1.0 - config.PAINT_FADE_START))
        return points

    def _render(self, strokes, shape):
        """Çizgilerin ((x1, y1, x2, y2), ışık, zemin payı) katmanı; çizilecek bir şey yoksa None."""
        paths = [(path, s.color) for s in strokes if (path := self._path(s)) is not None]
        live = any(s is self._current for s in strokes)
        spots = [path[:, :2] for path, _ in paths] + ([self._pen[None, :]] if live else [])
        if not spots:
            return None
        everything = np.concatenate(spots)
        pad = 2.0 * config.PAINT_TIP_RADIUS + config.PAINT_WIDTH_SLOW + 3.5 * config.PAINT_GLOW_SIGMA
        x1, y1 = np.maximum(np.floor(everything.min(axis=0) - pad), 0).astype(int)
        x2, y2 = np.minimum(np.ceil(everything.max(axis=0) + pad), shape[::-1]).astype(int)
        if x2 <= x1 or y2 <= y1:
            return None
        height, width = y2 - y1, x2 - x1
        sharp = np.zeros((height, width, 3), np.uint8)
        small = np.zeros((max(height // _GLOW_SCALE, 1), max(width // _GLOW_SCALE, 1), 3), np.uint8)
        origin = np.array((x1, y1))
        shrink = np.array((small.shape[1] / width, small.shape[0] / height))
        for path, color in paths:
            self._draw_path(sharp, small, path, color, origin, shrink)
        if live:
            self._draw_tip(sharp, small, origin, shrink)
        light, keep = neon_light(sharp, small, config.PAINT_GLOW_SIGMA / _GLOW_SCALE, 1.15, config.PAINT_SHADE)
        return (x1, y1, x2, y2), light, keep

    @staticmethod
    def _draw_path(sharp, small, path, color, origin, shrink):
        """Aynı kalınlık ve parlaklıktaki ardışık noktalar tek polyline olur: renkli gövde, beyaz-sıcak çekirdek."""
        hot = color + 0.85 * (_WHITE - color)
        local = path[:, :2] - origin
        tiny = (local + 0.5) * shrink - 0.5
        widths = np.maximum(np.round(path[:, 2]), 1.0)
        levels = np.ceil(path[:, 3] * _FADE_STEPS) / _FADE_STEPS
        change = np.flatnonzero((np.diff(widths) != 0) | (np.diff(levels) != 0)) + 1
        bounds = [0, *change.tolist(), len(path)]
        runs = [(slice(a, b + 1), widths[a], levels[a]) for a, b in zip(bounds, bounds[1:]) if levels[a] > 0.0]
        for part, width, level in runs:
            draw_polyline(small, tiny[part], color * level, 2.2 * width / _GLOW_SCALE)
            draw_polyline(sharp, local[part], color * level, width)
        for part, width, level in runs:  # çekirdek hep üstte: kesişen gövde onu örtmez
            draw_polyline(sharp, local[part], hot * level, 0.45 * width)

    def _draw_tip(self, sharp, small, origin, shrink):
        """Kalem ucundaki titreşen küçük ışık kıvılcımı."""
        color = self._current.color
        hot = color + 0.9 * (_WHITE - color)
        local = self._pen - origin
        radius = config.PAINT_TIP_RADIUS * (0.85 + 0.3 * self._rays[0, 1])
        draw_disc(small, (local + 0.5) * shrink - 0.5, radius / _GLOW_SCALE, color)
        for angle, size in self._rays:
            end = local + 1.5 * radius * size * np.array((math.cos(angle), math.sin(angle)))
            draw_polyline(sharp, np.stack((local, end)), hot, config.UI_SCALE)
        draw_disc(sharp, local, 0.40 * radius, hot)
