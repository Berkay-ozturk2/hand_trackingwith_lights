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
_GLOW_SCALE = 4  # hale katmanı 1/4 çözünürlükte (plazma arkıyla aynı)
_FADE_STEPS = 16  # sönme bu kadar parlaklık kademesiyle çizilir
_DECIMATE_PX = 10.0  # sık noktalarda kalın çizgi segment patlamasını önler; 1 Chaikin geçişi ~5 px aralık verir
_WHITE = np.array((255, 250, 240), np.float32)  # (B, G, R) beyaz-sıcak


def _ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _decimate(points, min_step):
    """Uçları koruyarak birbirine çok yakın ardışık düğümleri eler."""
    if len(points) < 4:
        return points
    xy = points[:, :2]
    steps = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    keep = [0]
    acc = 0.0
    last = len(points) - 1
    for i, d in enumerate(steps, start=1):
        acc += float(d)
        if acc >= min_step or i == last:
            keep.append(i)
            acc = 0.0
    if keep[-1] != last:
        keep.append(last)
    return points[keep]


def _smooth(points):
    """Chaikin köşe yumuşatma; uçlar yerinde kalır, sık noktalar önce seyreltilir."""
    points = _decimate(points, _DECIMATE_PX * config.UI_SCALE)
    if len(points) >= 3:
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
        self._sharp_buf = None
        self._small_buf = None
        self._light_buf = None
        self._keep_buf = None
        self._live_state = None  # HOLD canlı çizgi artımlı önbelleği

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
        self._live_state = None
        self._version += 1

    def undo_stroke(self):
        """U: son görünür çizgiyi siler; çizgi yoksa False."""
        for index in range(len(self.strokes) - 1, -1, -1):
            if self.strokes[index].visible:
                if self.strokes[index] is self._current:
                    self._current = None
                    self._live_state = None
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
        self._live_state = None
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
                self._live_state = None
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
        gain = 1.0 + config.PAINT_BEAT_GAIN * self.flash
        if self._mode == "HOLD":  # biten çizgiler önbellekten; uzun canlı çizgi artımlı pişirilir
            key = (self._version, shape)
            if self._cache is None or self._cache[0] != key:
                self._cache = (key, self._render([s for s in self.strokes if s is not self._current],
                                                 shape, copy_out=True))
            if self._cache[1] is not None:
                self._composite(frame, *self._cache[1], gain)
            if self._current is not None:
                self._draw_hold_live(frame, shape, gain)
            return
        self._live_state = None
        layer = self._render(self.strokes, shape, copy_out=False)
        if layer is not None:
            self._composite(frame, *layer, gain)

    def _composite(self, frame, box, light, keep, gain):
        x1, y1, x2, y2 = box
        if gain > 1.01:
            h, w = y2 - y1, x2 - x1
            if self._light_buf is None or self._light_buf.shape[0] < h or self._light_buf.shape[1] < w:
                self._light_buf = np.empty((max(h, 360), max(w, 640), 3), np.uint8)
            light = cv2.convertScaleAbs(light, dst=self._light_buf[:h, :w], alpha=gain)
        add_light(frame[y1:y2, x1:x2], light, keep)

    def _draw_hold_live(self, frame, shape, gain):
        """HOLD modunda süren çizgiyi artımlı katmanda tutar: büyük kopya olmadan yalnızca yeni uç çizilir."""
        stroke = self._current
        pts = stroke.points
        if len(pts) < 12:
            self._live_state = None
            layer = self._render([stroke], shape, copy_out=False)
            if layer is not None:
                self._composite(frame, *layer, gain)
            return
        height, width = shape
        sh, sw = max(height // _GLOW_SCALE, 1), max(width // _GLOW_SCALE, 1)
        state = self._live_state
        if (state is None or state["stroke"] is not stroke or state["shape"] != shape
                or state["baked"] > len(pts)):
            state = self._live_state = {
                "stroke": stroke, "shape": shape, "baked": 0, "dist": 0.0, "box": None,
                "sharp": np.zeros((height, width, 3), np.uint8),
                "small": np.zeros((sh, sw, 3), np.uint8),
                "light": np.zeros((height, width, 3), np.uint8),
                "keep": np.full((height, width, 3), 255, np.uint8),
            }
        origin = np.zeros(2)
        shrink = np.array((sw / width, sh / height))
        pad = 2.0 * config.PAINT_TIP_RADIUS + config.PAINT_WIDTH_SLOW + 3.5 * config.PAINT_GLOW_SIGMA
        settle_to = len(pts) - 3
        if settle_to > state["baked"]:
            start = max(0, state["baked"] - 2)
            chunk = np.array(pts[start:settle_to], np.float64)
            if start > 0:
                seg_dist = state["dist"]
                prev_steps = np.hypot(*np.diff(np.array(pts[start:state["baked"] + 1], np.float64)[:, :2], axis=0).T) if state["baked"] > start else ()
                base_along = max(0.0, seg_dist - float(np.sum(prev_steps)))
            else:
                base_along = 0.0
            new_steps = np.hypot(*np.diff(np.array(pts[max(0, state["baked"] - 1):settle_to], np.float64)[:, :2], axis=0).T)
            state["dist"] += float(np.sum(new_steps))
            path = self._smooth_chunk(chunk, base_along, live=True)
            if path is not None:
                self._draw_path(state["sharp"], state["small"], path, stroke.color, origin, shrink)
                self._refresh_neon_rect(state, path[:, :2], pad, shape)
            state["baked"] = settle_to
        tail_start = max(0, state["baked"] - 2)
        tail_rows = list(pts[tail_start:]) + [(*self._pen, self._width, self._fade_clock)]
        tail_path = self._smooth_chunk(np.array(tail_rows, np.float64), max(0.0, state["dist"]), live=True)
        tip_spots = [self._pen[None, :]] + ([tail_path[:, :2]] if tail_path is not None else [])
        tip_all = np.concatenate(tip_spots)
        tx1, ty1 = np.maximum(np.floor(tip_all.min(axis=0) - pad), 0).astype(int)
        tx2, ty2 = np.minimum(np.ceil(tip_all.max(axis=0) + pad), shape[::-1]).astype(int)
        box = state["box"]
        if tx2 > tx1 and ty2 > ty1:
            box = (tx1, ty1, tx2, ty2) if box is None else (
                min(box[0], tx1), min(box[1], ty1), max(box[2], tx2), max(box[3], ty2))
        if box is None:
            return
        bx1, by1, bx2, by2 = box
        # Yalnızca küçük kuyruk kutusunu geçici olarak state katmanına yama yapıp geri al: büyük kopya yok.
        if tx2 > tx1 and ty2 > ty1:
            sx1, sy1 = max(tx1 // _GLOW_SCALE, 0), max(ty1 // _GLOW_SCALE, 0)
            sx2, sy2 = min((tx2 + _GLOW_SCALE - 1) // _GLOW_SCALE, sw), min((ty2 + _GLOW_SCALE - 1) // _GLOW_SCALE, sh)
            t_sharp = state["sharp"][ty1:ty2, tx1:tx2].copy()
            t_small = state["small"][sy1:sy2, sx1:sx2].copy()
            t_origin = np.array((tx1, ty1))
            t_small_origin = np.array((sx1 * _GLOW_SCALE, sy1 * _GLOW_SCALE))
            t_shrink = np.array((t_small.shape[1] / max((sx2 - sx1) * _GLOW_SCALE, 1),
                                 t_small.shape[0] / max((sy2 - sy1) * _GLOW_SCALE, 1)))
            if tail_path is not None:
                self._draw_path_split(t_sharp, t_small, tail_path, stroke.color, t_origin, t_small_origin, t_shrink)
            self._draw_tip_split(t_sharp, t_small, t_origin, t_small_origin, t_shrink)
            t_light, t_keep = neon_light(t_sharp, t_small, config.PAINT_GLOW_SIGMA / _GLOW_SCALE,
                                         1.15, config.PAINT_SHADE)
            light_slot = state["light"][ty1:ty2, tx1:tx2]
            keep_slot = state["keep"][ty1:ty2, tx1:tx2]
            saved_light, saved_keep = light_slot.copy(), keep_slot.copy()
            light_slot[:] = t_light
            keep_slot[:] = t_keep
            try:
                self._composite(frame, box, state["light"][by1:by2, bx1:bx2], state["keep"][by1:by2, bx1:bx2], gain)
            finally:
                light_slot[:] = saved_light
                keep_slot[:] = saved_keep
            return
        self._composite(frame, box, state["light"][by1:by2, bx1:bx2], state["keep"][by1:by2, bx1:bx2], gain)

    @staticmethod
    def _refresh_neon_rect(state, xy, pad, shape):
        """Yeni pişirilen noktaların kirli dikdörtgeninde neon_light güncellemesi."""
        height, width = shape
        x1, y1 = np.maximum(np.floor(xy.min(axis=0) - pad), 0).astype(int)
        x2, y2 = np.minimum(np.ceil(xy.max(axis=0) + pad), shape[::-1]).astype(int)
        if x2 <= x1 or y2 <= y1:
            return
        sh, sw = state["small"].shape[:2]
        # 1/4 ızgara sınırlarına hizala: komşu yamalar arasında dikiş oluşmaz
        sx1, sy1 = max(x1 // _GLOW_SCALE, 0), max(y1 // _GLOW_SCALE, 0)
        sx2, sy2 = min((x2 + _GLOW_SCALE - 1) // _GLOW_SCALE, sw), min((y2 + _GLOW_SCALE - 1) // _GLOW_SCALE, sh)
        ax1, ay1 = sx1 * _GLOW_SCALE, sy1 * _GLOW_SCALE
        ax2, ay2 = min(sx2 * _GLOW_SCALE, width), min(sy2 * _GLOW_SCALE, height)
        if ax2 <= ax1 or ay2 <= ay1 or sx2 <= sx1 or sy2 <= sy1:
            return
        sharp_view = state["sharp"][ay1:ay2, ax1:ax2]
        small_view = state["small"][sy1:sy2, sx1:sx2]
        neon_light(sharp_view, small_view, config.PAINT_GLOW_SIGMA / _GLOW_SCALE, 1.15, config.PAINT_SHADE,
                   light_dst=state["light"][ay1:ay2, ax1:ax2], keep_dst=state["keep"][ay1:ay2, ax1:ax2])
        box = state["box"]
        state["box"] = (ax1, ay1, ax2, ay2) if box is None else (
            min(box[0], ax1), min(box[1], ay1), max(box[2], ax2), max(box[3], ay2))

    def _smooth_chunk(self, rows, base_along, live):
        if len(rows) < 2:
            return None
        points = _smooth(rows)
        along = base_along + np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))))
        ends = along if live else np.minimum(along, along[-1] - along)
        points[:, 2] *= 0.35 + 0.65 * np.minimum(ends / config.PAINT_TAPER, 1.0)
        age = (self._fade_clock - points[:, 3]) / config.PAINT_FADE_SECONDS
        points[:, 3] = 1.0 - _ease((age - config.PAINT_FADE_START) / (1.0 - config.PAINT_FADE_START))
        return points

    def _path(self, stroke):
        """Çizginin yumuşatılmış (x, y, kalınlık, parlaklık) noktaları; tek noktaysa None."""
        rows = list(stroke.points)
        live = stroke is self._current
        if live:  # çizgi kalemin ucuna kadar uzanır
            rows.append((*self._pen, self._width, self._fade_clock))
        if len(rows) < 2:
            return None
        return self._smooth_chunk(np.array(rows, np.float64), 0.0, live)

    def _ensure_buffers(self, height, width, sh, sw):
        if self._sharp_buf is None or self._sharp_buf.shape[0] < height or self._sharp_buf.shape[1] < width:
            bh = max(height, self._sharp_buf.shape[0] if self._sharp_buf is not None else 360)
            bw = max(width, self._sharp_buf.shape[1] if self._sharp_buf is not None else 640)
            self._sharp_buf = np.empty((bh, bw, 3), np.uint8)
            self._light_buf = np.empty((bh, bw, 3), np.uint8)
            self._keep_buf = np.empty((bh, bw, 3), np.uint8)
        if self._small_buf is None or self._small_buf.shape[0] < sh or self._small_buf.shape[1] < sw:
            bsh = max(sh, self._small_buf.shape[0] if self._small_buf is not None else 180)
            bsw = max(sw, self._small_buf.shape[1] if self._small_buf is not None else 320)
            self._small_buf = np.empty((bsh, bsw, 3), np.uint8)
        sharp = self._sharp_buf[:height, :width]
        small = self._small_buf[:sh, :sw]
        sharp.fill(0)
        small.fill(0)
        return sharp, small, self._light_buf[:height, :width], self._keep_buf[:height, :width]

    def _render(self, strokes, shape, copy_out=False):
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
        sh, sw = max(height // _GLOW_SCALE, 1), max(width // _GLOW_SCALE, 1)
        sharp, small, light_dst, keep_dst = self._ensure_buffers(height, width, sh, sw)
        origin = np.array((x1, y1))
        shrink = np.array((sw / width, sh / height))
        for path, color in paths:
            self._draw_path(sharp, small, path, color, origin, shrink)
        if live:
            self._draw_tip(sharp, small, origin, shrink)
        light, keep = neon_light(sharp, small, config.PAINT_GLOW_SIGMA / _GLOW_SCALE, 1.15,
                                 config.PAINT_SHADE, light_dst=light_dst, keep_dst=keep_dst)
        if copy_out:
            return (x1, y1, x2, y2), light.copy(), keep.copy()
        return (x1, y1, x2, y2), light, keep

    @staticmethod
    def _draw_path(sharp, small, path, color, origin, shrink):
        """Aynı kalınlık ve parlaklıktaki ardışık noktalar tek polyline olur: renkli gövde, beyaz-sıcak çekirdek."""
        LightPaintSystem._draw_path_split(sharp, small, path, color, origin, origin, shrink)

    @staticmethod
    def _draw_path_split(sharp, small, path, color, origin, small_origin, shrink):
        hot = color + 0.85 * (_WHITE - color)
        local = path[:, :2] - origin
        tiny = (path[:, :2] - small_origin + 0.5) * shrink - 0.5
        widths = np.maximum(np.round(path[:, 2]), 1.0)
        levels = np.ceil(path[:, 3] * _FADE_STEPS) / _FADE_STEPS
        change = np.flatnonzero((np.diff(widths) != 0) | (np.diff(levels) != 0)) + 1
        bounds = [0, *change.tolist(), len(path)]
        runs = [(slice(a, b + 1), widths[a], levels[a]) for a, b in zip(bounds, bounds[1:]) if levels[a] > 0.0]
        for part, width, level in runs:
            # Hale katmanı bulanıklaştırılacağı ve gövde hale içinde kaldığı için LINE_8 yeterlidir.
            draw_polyline(small, tiny[part], color * level, 2.2 * width / _GLOW_SCALE, cv2.LINE_8)
            draw_polyline(sharp, local[part], color * level, width, cv2.LINE_8)
        for part, width, level in runs:  # keskin beyaz-sıcak çekirdek AA ile üstte
            draw_polyline(sharp, local[part], hot * level, 0.45 * width, cv2.LINE_AA)

    def _draw_tip(self, sharp, small, origin, shrink):
        """Kalem ucundaki titreşen küçük ışık kıvılcımı."""
        self._draw_tip_split(sharp, small, origin, origin, shrink)

    def _draw_tip_split(self, sharp, small, origin, small_origin, shrink):
        color = self._current.color
        hot = color + 0.9 * (_WHITE - color)
        local = self._pen - origin
        tiny = (self._pen - small_origin + 0.5) * shrink - 0.5
        radius = config.PAINT_TIP_RADIUS * (0.85 + 0.3 * self._rays[0, 1])
        draw_disc(small, tiny, radius / _GLOW_SCALE, color, cv2.LINE_8)
        for angle, size in self._rays:
            end = local + 1.5 * radius * size * np.array((math.cos(angle), math.sin(angle)))
            draw_polyline(sharp, np.stack((local, end)), hot, config.UI_SCALE)
        draw_disc(sharp, local, 0.40 * radius, hot)
