"""İki el arasında titreşen fraktal plazma arkı.

Q tuşuyla her iki modda, Işık Paslaşma modunda ayrıca iki elin kıskacıyla açılır. Çizim yalnızca
arkı çevreleyen kutuda, uint8 katmanlarla yapılır.
"""

import math
from dataclasses import dataclass

import numpy as np

import config
from detector import Gesture

from .common import (TAU, add_light, draw_disc, draw_polyline, neon_light, shift_hue,
                     theme_color)

_GLOW_SCALE = 4  # hale katmanı 1/4 çözünürlükte
_STRANDS = 4  # ana hat + en çok 3 ikincil hat
_LEVELS = 6  # orta nokta öteleme adımı: 2^6 parça
_WHITE = np.array((255, 250, 240), np.float32)  # (B, G, R) beyaz-sıcak


def _ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _fractal(rng, count, levels):
    """Orta nokta öteleme: (count, 2^levels + 1) sapma; uçlar 0, genlik yaklaşık -1..1."""
    path, amplitude = np.zeros((count, 2), np.float32), 0.42
    for _ in range(levels):
        middle = (path[:, :-1] + path[:, 1:]) / 2.0
        middle += rng.uniform(-amplitude, amplitude, middle.shape)
        finer = np.empty((count, path.shape[1] + middle.shape[1]), np.float32)
        finer[:, 0::2], finer[:, 1::2] = path, middle
        path, amplitude = finer, amplitude * 0.64
    return path


def _bolt(start, end, offsets):
    """start-end doğrusunu, dikine offsets (piksel) kadar saptırır: (N, 2) nokta."""
    chord = end - start
    length = float(np.hypot(*chord))
    along = chord / length if length > 1e-3 else np.array((1.0, 0.0))
    t = np.linspace(0.0, 1.0, len(offsets))[:, None]
    return start + t * chord + offsets[:, None] * np.array((-along[1], along[0]))


@dataclass
class _Branch:
    """Vuruşta ana hattan dışa fırlayan kısa yan yıldırım."""

    index: int  # ana hattaki çıkış noktası
    angle: float  # ark yönüne göre açı, radyan
    length: float  # piksel
    shape: np.ndarray
    age: float = 0.0


class PlasmaArcSystem:
    """Her karede update(), ışık motorundan sonra draw() çağrılır."""

    def __init__(self, seed=11):
        self.enabled = False
        self.level = 0.0  # 0..1 yumuşatılmış ark gücü
        self.flash = 0.0  # vuruş parlaması, 0..1
        self.branches = []
        self.sparks = []  # [x, y, vx, vy, yaş]
        self._rng = np.random.default_rng(seed)
        self._ends = None  # iki temas noktası (2, 2); el kaybolunca sönerken son yer kalır
        self._ids = None  # arkı taşıyan iki elin kimliği
        self._grip = np.zeros(2)  # 0: avuç merkezi, 1: kıskaç ucu (yumuşak geçiş)
        self._linked = False  # ark kurulu; aşırı mesafede kopar
        self._reach = 1.0  # 1: normal mesafe, 0: kopma sınırı
        self._closeness = 0.0  # 1: eller bitişik
        self._bass = 0.0
        self._beat_seen = None
        self._colors = None  # (ana, ikincil) renk
        self._flicker = 1.0
        self._spark_debt = 0.0
        self._pinch_time = self._fist_time = 0.0
        self._pinch_ready = self._fist_ready = True  # hareket bırakılmadan yeniden tetiklenmez
        self._blend = 0.0
        self._to = _fractal(self._rng, _STRANDS, _LEVELS)
        self._refresh()

    # ---- Açma / kapama ----

    def toggle(self):
        """Q: arkı açar/kapatır ve yeni durumu döndürür."""
        if self.enabled:
            self.close()
        else:
            self._open()
        return self.enabled

    def close(self):
        self.enabled = False
        self._pinch_time = self._fist_time = 0.0
        self._pinch_ready = False
        self._ids = None

    def _open(self, ids=None):
        self.enabled, self._ids = True, ids
        self._pinch_time = self._fist_time = 0.0
        self._pinch_ready = self._fist_ready = False

    def _update_gestures(self, dt, orb_mode, hands):
        """Yalnızca ORB PASS: iki kıskaç arkı açar, yumruk kapatır."""
        pinching = [hand for hand in hands if hand.is_pinching]
        fist = any(hand.pose is Gesture.FIST for hand in hands)
        if len(pinching) < 2:
            self._pinch_ready = True
        if not fist:
            self._fist_ready = True
        opening = orb_mode and not self.enabled and self._pinch_ready and len(pinching) >= 2
        closing = orb_mode and self.enabled and self._fist_ready and fist
        self._pinch_time = self._pinch_time + dt if opening else 0.0
        self._fist_time = self._fist_time + dt if closing else 0.0
        if self._pinch_time >= config.PLASMA_HOLD_SECONDS:
            self._open(tuple(hand.hand_id for hand in pinching[:2]))
        elif self._fist_time >= config.PLASMA_HOLD_SECONDS:
            self.close()

    # ---- Fizik ----

    @property
    def light_source(self):
        """Çevre aydınlatması (x, y, (B, G, R), yoğunluk, 0, 0): iki elin ortası; ark yoksa None."""
        if self.level < 0.02:
            return None
        x, y = self._ends.mean(axis=0)
        color = self._colors[0] + 0.25 * (_WHITE - self._colors[0])
        intensity = self.level * (0.60 + 0.30 * self._closeness) * self._flicker
        return (float(x), float(y), tuple(float(c) for c in color),
                min(intensity + 0.35 * self.level * self.flash, 1.4), 0.0, 0.0)

    def update(self, dt, control, hands, audio=None):
        """Arkı bir adım ilerletir. hands: HandState listesi, audio: AudioState ya da None."""
        dt = min(max(dt, 0.0), 0.1)
        self._update_gestures(dt, control.orb_mode, hands)
        self._update_colors(dt, control)
        new_beat = self._update_audio(dt, audio)
        pair = self._pick(hands) if self.enabled else None
        goal = 0.0
        if pair is not None and not (control.lights_off and not control.orb_mode):
            goal = self._stretch(dt, pair, control.orb_mode)
        else:
            self._linked = False  # el çıkması kopma değildir: ark kıvılcımsız söner
        tau = config.PLASMA_RISE_TAU if goal > self.level else config.PLASMA_FALL_TAU
        self.level += (goal - self.level) * (1.0 - math.exp(-dt / tau))
        if goal == 0.0 and self.level < 0.01:
            self.level = 0.0
        if new_beat and goal > 0.0:
            self._strike()
        self._animate(dt)

    def _pick(self, hands):
        """Arkı taşıyan iki el: önceki çift sürer, eksilenin yerine kadrajdaki başka el geçer."""
        if len(hands) < 2:
            return None
        ids = self._ids or ()
        kept = [next((h for h in hands if h.hand_id is not None and h.hand_id == i), None) for i in ids]
        spare = [h for h in hands if all(h is not k for k in kept)]
        pair = [hand or spare.pop(0) for hand in (kept if len(kept) == 2 else (None, None))]
        self._ids = tuple(hand.hand_id for hand in pair)
        return pair

    def _stretch(self, dt, pair, orb_mode):
        """Uçları ellere bağlar, mesafeden gücü hesaplar; hedef ark gücünü döndürür."""
        pinch = np.array([float(orb_mode and hand.is_pinching) for hand in pair])
        if self._ends is None or self.level == 0.0:
            self._grip = pinch
        self._grip = self._grip + (pinch - self._grip) * (1.0 - math.exp(-dt / config.PLASMA_GRIP_TAU))
        palms = np.array([hand.center for hand in pair])
        tips = np.array([hand.pinch_point for hand in pair])
        self._ends = palms + (tips - palms) * self._grip[:, None]
        distance = float(np.hypot(*(self._ends[1] - self._ends[0])))
        # Kopan ark, eller sınırın biraz içine dönünce yeniden kurulur (sınırda yanıp sönmesin).
        limit = config.PLASMA_BREAK_DIST * (1.0 if self._linked else 0.92)
        if distance >= limit:
            if self._linked:
                self._linked = False
                self.level *= 0.3
                self._emit_sparks(config.PLASMA_BREAK_SPARKS)
            return 0.0
        self._linked = True
        span = config.PLASMA_BREAK_DIST - config.PLASMA_MAX_DIST
        self._reach = 1.0 - _ease((distance - config.PLASMA_MAX_DIST) / span)
        self._closeness = 1.0 - min(distance / config.PLASMA_MAX_DIST, 1.0)
        if self._reach < 0.7:  # gerilen ark kopmadan önce tek tük kıvılcım saçar
            self._spark_debt += dt * config.PLASMA_STRETCH_SPARKS * (1.0 - self._reach)
            self._emit_sparks(int(self._spark_debt))
            self._spark_debt %= 1.0
        return (0.25 + 0.75 * self._reach) * (0.82 + 0.18 * self._closeness)

    def _update_colors(self, dt, control):
        theme = theme_color(control)
        if theme is None:
            goal = np.array(config.PLASMA_COLORS, np.float32)
        else:
            goal = np.stack((np.array(theme, np.float32), shift_hue(theme, config.PLASMA_SIDE_HUE)))
        if self._colors is None or self.level == 0.0:
            self._colors = goal
        self._colors = self._colors + (goal - self._colors) * (1.0 - math.exp(-dt / 0.15))

    def _update_audio(self, dt, audio):
        """Bası yumuşatır; bu karede yeni bir vuruş varsa True."""
        live = audio is not None and audio.available
        bass = min(max(audio.bass, 0.0), 1.0) if live else 0.0
        self._bass += (bass - self._bass) * (1.0 - math.exp(-dt / config.PLASMA_BASS_TAU))
        fresh = live and self._beat_seen is not None and audio.beat_id != self._beat_seen
        self._beat_seen = audio.beat_id if live else None
        return fresh

    def _strike(self):
        """Yeni vuruş: anlık parlama ve ana hattan 2-4 yan çatal."""
        self.flash = 1.0
        count = int(self._rng.integers(2, 5))
        for number in range(count):  # çatallar hat boyunca dağılır, yönleri sırayla iki yana
            t = 0.15 + 0.70 * (number + self._rng.uniform(0.1, 0.9)) / count
            side = 1.0 if number % 2 else -1.0
            self.branches.append(_Branch(
                index=round(t * (1 << _LEVELS)),
                angle=side * float(self._rng.uniform(0.5, 1.2)),
                length=config.PLASMA_BRANCH_LENGTH * float(self._rng.uniform(0.6, 1.0)),
                shape=_fractal(self._rng, 1, 4)[0]))

    def _refresh(self):
        """Hatların bir sonraki fraktal biçimi ve temas noktalarının kısa dikenleri."""
        self._from, self._to = self._to, _fractal(self._rng, _STRANDS, _LEVELS)
        self._spikes = np.stack((self._rng.uniform(0.0, TAU, (2, 4)),
                                 self._rng.uniform(0.5, 1.0, (2, 4))), axis=2)

    def _animate(self, dt):
        """Biçim, titreşim, çatal ve kıvılcımları ilerletir."""
        self.flash *= math.exp(-dt / config.PLASMA_FLASH_TAU)
        self._blend += dt * config.PLASMA_REFRESH_HZ * (1.0 + self._closeness + 0.5 * self._bass)
        if self._blend >= 1.0:
            self._blend %= 1.0
            self._refresh()
        depth = 0.10 + 0.12 * self._closeness
        goal = 1.0 + float(self._rng.uniform(-depth, depth))
        self._flicker += (goal - self._flicker) * (1.0 - math.exp(-dt / 0.03))
        for branch in self.branches:
            branch.age += dt
        self.branches = [b for b in self.branches
                         if b.age < config.PLASMA_BRANCH_LIFE and self.level > 0.0]
        for spark in self.sparks:
            spark[0] += spark[2] * dt
            spark[1] += spark[3] * dt
            spark[3] += config.PLASMA_SPARK_GRAVITY * dt
            spark[4] += dt
        self.sparks = [s for s in self.sparks if s[4] < config.PLASMA_SPARK_LIFE]

    def _emit_sparks(self, count):
        for _ in range(min(count, config.PLASMA_MAX_SPARKS - len(self.sparks))):
            x, y = self._ends[0] + (self._ends[1] - self._ends[0]) * self._rng.uniform(0.0, 1.0)
            angle = self._rng.uniform(0.0, TAU)
            speed = config.PLASMA_SPARK_SPEED * self._rng.uniform(0.3, 1.0)
            self.sparks.append([x, y, speed * math.cos(angle), speed * math.sin(angle), 0.0])

    # ---- Çizim ----

    def _strands(self):
        """Ana hat ve ikincil hatların noktaları: (_STRANDS, N, 2)."""
        shapes = self._from + (self._to - self._from) * _ease(self._blend)
        shapes[1:] = 0.55 * shapes[0] + 0.80 * shapes[1:]  # ana hattı kayarak izler
        distance = float(np.hypot(*(self._ends[1] - self._ends[0])))
        swing = distance * (0.15 + 0.10 * self._closeness) * (1.0 + 1.1 * self._bass + 0.4 * self.flash)
        swing = min(max(swing, 8.0 * config.UI_SCALE), config.PLASMA_MAX_SWING)
        return [_bolt(*self._ends, shape * swing) for shape in shapes]

    def _lines(self):
        """Arkadan öne (noktalar, renk, kalınlık, hale kalınlığı); kalınlıklar 720p pikselidir."""
        lines = []
        if self.level >= 0.02:
            power = self.level * self._flicker * (1.0 + 0.5 * self.flash)
            thin = 0.45 + 0.55 * self._reach + 0.35 * self._closeness
            main_color, side_color = self._colors
            hot = main_color + 0.80 * (_WHITE - main_color)
            strands = self._strands()
            # Eller yaklaşınca üçüncü ikincil hat da belirir.
            weights = (0.75, 0.60, 0.60 * _ease(2.0 * self._closeness))
            for points, weight, tone in zip(strands[1:], weights, (side_color, main_color, side_color)):
                if weight > 0.02:
                    lines.append((points, tone * power * weight, 1.3 * thin, 5.0 * thin))
            for branch in self.branches:
                fade = 1.0 - branch.age / config.PLASMA_BRANCH_LIFE
                start = strands[0][branch.index]
                chord = self._ends[1] - self._ends[0]
                angle = math.atan2(chord[1], chord[0]) + branch.angle
                length = branch.length * (0.4 + 0.6 * _ease(branch.age / 0.08))  # dışa fırlar
                end = start + length * np.array((math.cos(angle), math.sin(angle)))
                points = _bolt(start, end, branch.shape * 0.30 * length)
                lines.append((points, main_color * power * fade, 1.6, 6.0))
                lines.append((points[:len(points) // 2 + 1], hot * power * fade, 1.6, 0.0))
            for end, spikes in zip(self._ends, self._spikes):
                for angle, size in spikes:
                    length = config.PLASMA_CONTACT_RADIUS * 1.5 * size
                    tip = end + length * np.array((math.cos(angle), math.sin(angle)))
                    lines.append((np.stack((end, tip)), hot * power * 0.7, 1.0, 0.0))
            lines.append((strands[0], main_color * power, 4.0 * thin, 11.0 * thin))
            lines.append((strands[0], hot * power, 2.0 * thin, 0.0))
        for x, y, vx, vy, age in self.sparks:
            fade = 1.0 - age / config.PLASMA_SPARK_LIFE
            tone = self._colors[0] + 0.6 * (_WHITE - self._colors[0])
            lines.append((np.array(((x, y), (x - 0.03 * vx, y - 0.03 * vy))), tone * fade, 1.6, 4.0))
        return lines

    def draw(self, frame):
        """Arkı kareye yerinde, yalnızca çevresindeki kutuda ışık olarak ekler."""
        lines = self._lines()
        if not lines:
            return
        everything = np.concatenate([line[0] for line in lines])
        pad = config.PLASMA_CONTACT_RADIUS + 3.5 * config.PLASMA_GLOW_SIGMA
        x1, y1 = np.maximum(np.floor(everything.min(axis=0) - pad), 0).astype(int)
        x2, y2 = np.minimum(np.ceil(everything.max(axis=0) + pad), frame.shape[1::-1]).astype(int)
        if x2 <= x1 or y2 <= y1:
            return
        area = frame[y1:y2, x1:x2]
        height, width = area.shape[:2]
        small = np.zeros((max(height // _GLOW_SCALE, 1), max(width // _GLOW_SCALE, 1), 3), np.uint8)
        sharp = np.zeros_like(area)
        origin = np.array((x1, y1))
        shrink = np.array((small.shape[1] / width, small.shape[0] / height))
        for points, color, thickness, glow in lines:
            local = points - origin
            if glow > 0.0:
                draw_polyline(small, (local + 0.5) * shrink - 0.5, color,
                              glow / _GLOW_SCALE * config.UI_SCALE)
            draw_polyline(sharp, local, color, thickness * config.UI_SCALE)
        if self.level >= 0.02:
            self._draw_contacts(sharp, small, origin, shrink)
        light, keep = neon_light(sharp, small, config.PLASMA_GLOW_SIGMA / _GLOW_SCALE,
                                 1.15 + 0.5 * self.flash, config.PLASMA_SHADE)
        add_light(area, light, keep)

    def _draw_contacts(self, sharp, small, origin, shrink):
        """İki avuçtaki plazma çekirdeği: halede renkli küre, üstünde küçük beyaz-sıcak nokta."""
        power = self.level * self._flicker * (1.0 + 0.4 * self.flash)
        main_color = self._colors[0]
        hot = main_color + 0.85 * (_WHITE - main_color)
        for number, end in enumerate(self._ends):
            throb = 0.85 + 0.30 * float(self._spikes[number, 0, 1]) + 0.25 * self._bass
            radius = config.PLASMA_CONTACT_RADIUS * throb
            local = end - origin
            glow = (local + 0.5) * shrink - 0.5
            draw_disc(small, glow, radius / _GLOW_SCALE, main_color * power)
            draw_disc(small, glow, 0.45 * radius / _GLOW_SCALE, hot * power)
            draw_disc(sharp, local, 0.22 * radius, hot * power)
