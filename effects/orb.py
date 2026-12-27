"""Işık Paslaşma (Light Orb Pass) topu: durumlar, fizik, portal, kuyruk ve kelebek/kristal geçişleri."""

import math
from collections import deque
from enum import Enum
from itertools import combinations

import cv2
import numpy as np

import config
from detector import OPEN_POSES, THUMB_TIP, Gesture, is_butterfly

from .butterfly import CrystalButterflyFlock
from .common import TAU, _bake_glow, theme_color
from .crystals import CrystalSwarm
from .particles import ParticleSystem

_FINGERTIPS = (8, 12, 16, 20)


class OrbState(Enum):
    OFF = "OFF"
    HELD = "HELD"  # bir elin avuç merkezinde
    FLYING = "FLYING"  # serbest uçuşta
    SWARM = "SWARM"  # kristallere ayrılmış (CRYSTAL_SWARM)
    TORNADO = "TORNADO"  # elin üzerinde dönen konik sarmal (CRYSTAL_TORNADO)
    BUTTERFLIES = "BUTTERFLIES"  # kadrajda dolaşan kristal kelebekler; şıklatınca SWARM


def _segment_distance(point, start, end):
    """point'in start-end doğru parçasına en kısa uzaklığı (hızlı top kareler arasında geçmesin)."""
    px, py = point
    ax, ay = start
    dx, dy = end[0] - ax, end[1] - ay
    length = dx * dx + dy * dy
    t = 0.0 if length < 1e-9 else min(max(((px - ax) * dx + (py - ay) * dy) / length, 0.0), 1.0)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


class LightOrbSystem:
    """Işık topu: HELD (elde) -> FLYING (serbest) -> HELD (yakalanınca) fiziği ve çizimi.

    Eller HandState listesidir (hand_id, velocity, center, finger_count dolu olmalı).
    Çizim, önceden hesaplanmış radyal parlama sprite'larıyla uint8 ROI toplamasıdır.
    """

    def __init__(self):
        self.enabled = False
        self.state = OrbState.OFF
        self.pos = (0.0, 0.0)
        self.vel = (0.0, 0.0)
        self.holder = None  # tutan elin kimliği
        self.intensity = 0.0  # 0..1 yumuşak açılıp sönme; ışık ve çizim buna göre
        self.catches = 0
        self.throws = 0
        self._time = 0.0
        self._lost = 0.0
        self._open_time = 0.0
        self._blocked = {}  # el kimliği -> geri yakalama engelinin bittiği an
        self._trail = deque(maxlen=config.ORB_TRAIL_POINTS)
        self._ring = None  # [x, y, yaş]
        self._color = np.array(config.ORB_DEFAULT_COLOR, np.float32)
        core, glow = config.ORB_RADIUS, config.ORB_GLOW_RADIUS
        # Dış parlama: renkli, yumuşak düşüşlü; çekirdek: beyaz-sıcak, kenarı net küre
        self._glow = _bake_glow(
            glow,
            lambda d: 0.75 * np.exp(-(d / 0.38) ** 2) + 0.35 * np.exp(-(d / 0.8) ** 2) * (1.0 - d * d),
        )
        self._core = _bake_glow(core * 1.5, lambda d: np.exp(-(d * 1.5 / 1.1) ** 4))
        n = config.ORB_TRAIL_POINTS
        self._dots = [  # kuyruk noktaları küçük küreyle orantılı: eskiden yeniye 0.35 -> 1.0 çekirdek
            _bake_glow(core * (0.35 + 0.65 * k / max(n - 1, 1)) * 1.7,
                       lambda d: np.exp(-(d * 2.0) ** 2))
            for k in range(n)
        ]
        self._fist_time = 0.0
        self._open_held = 0.0  # tutan elin yumruk dışı kaldığı süre
        self._held_velocity = (0.0, 0.0)
        self._throw_ready = 0.0
        self._fist_grip = False  # yumrukla kilitli
        self.manual_grip = False  # L tuşuyla kilitli
        self._color_index = None  # C tuşu seçimi; None: seçili ışık rengi
        self._wait_release = False  # X sonrası açık el kapanana kadar yeniden doğma yok
        # Enerji portalı: HELD/FLYING üstünde bir biçim (PORTAL_HELD / PORTAL_FLYING)
        self.portal = False
        self._portal_k = 0.0  # 0 küçük top .. 1 tam portal (açılma/kapanma animasyonu)
        self._portal_charge = 0.0  # FIVE_SPLAYED sabit tutulma süresi
        self._portal_fist = 0.0
        self._sparks = []  # [x, y, vx, vy, yaş]
        self._rng = np.random.default_rng(7)
        self._portal_halo = _bake_glow(
            config.ORB_PORTAL_RADIUS * 1.3,
            lambda d: 0.55 * np.exp(-(d / 0.55) ** 2) + 0.30 * np.exp(-((d - 0.7) / 0.18) ** 2) * (1.0 - d * d),
        )
        self._halo_cache = {}
        # Kristal sürüsü: HELD üstünde VICTORY 0.35 sn -> SWARM; sürüde FIST 0.35 sn -> toplanıp HELD
        self.crystals = CrystalSwarm()
        self._victory_time = 0.0
        self._swarm_fist = 0.0
        self._fist_block = 0.0  # şıklatmadan sonra bu ana kadar FIST toplamaz
        self._vortex_time = 0.0
        self._vortex_hand = None
        self._gather_hand = None
        self._swarm_audio = (0.0, False)  # (bas, yeni vuruş): set_audio doldurur, update tüketir
        self._swarm_beat_id = None  # fiziğin gördüğü son beat_id
        self._audio_live = False
        self._audio_cool = 0.0
        self._audio_beat_id = None
        # Kelebek pozu: BUTTERFLY temasında kristal kelebekler, diğer temalarda parçacıklar çıkar
        self.butterflies = CrystalButterflyFlock()
        self.particles = ParticleSystem()  # P tuşunun teması da burada tutulur
        self._pose_time = 0.0
        self._pose_block = False  # X sonrası poz bırakılana kadar yeniden doğma yok

    # ---- Durum ----

    @property
    def gripped(self):
        """HELD iken avuca kilitli mi (yumruk veya L tuşu)."""
        return self.state is OrbState.HELD and (self._fist_grip or self.manual_grip)

    def clear(self):
        """X: topu, kristalleri ve kelebekleri siler; el açılıp kapanmadan yeniden doğmaz."""
        self._to_off()
        self._wait_release = self._pose_block = True

    def toggle_grip(self):
        """L: elde tutulan topu kilitler/çözer; top elde değilse bir şey yapmaz."""
        if self.state is OrbState.HELD:
            self.manual_grip = not self.manual_grip
            self._fist_grip = False
        return self.manual_grip

    def set_audio(self, audio, dt, lively=False):
        """M açıkken her güçlü bas vuruşunda (soğuma süreli) top/portal rengi ya da kristal teması ilerler.
        Sessizlikte hiçbir şey değişmez; C ile elle geçiş her zaman çalışır."""
        self.crystals.lively = lively
        self._audio_cool = max(self._audio_cool - max(dt, 0.0), 0.0)
        if audio is None or not audio.available:
            # M kapandı / ses yok: kristal fiziği aynı karede nötre döner.
            self._audio_live = False
            self._audio_beat_id = None
            self._swarm_beat_id = None
            self._swarm_audio = (0.0, False)
            return
        self._audio_live = True
        beat_id = audio.beat_id
        # Kristal/hortum fiziği: aynı karenin sesi update()'ten önce burada hazırlanır (draw'a
        # bağlı değil). Yeni vuruş yalnızca beat_id değişince üretilir ve update tüketene kadar
        # bekler; aynı beat_id ile tekrar tetiklenmez, SWARM <-> TORNADO geçişinde kaybolmaz.
        pending = self._swarm_audio[1]
        new_beat = self._swarm_beat_id is not None and beat_id != self._swarm_beat_id
        self._swarm_beat_id = beat_id
        self._swarm_audio = (float(audio.bass), bool(pending or new_beat))
        fresh = self._audio_beat_id is not None and beat_id != self._audio_beat_id
        self._audio_beat_id = beat_id
        if fresh and self.enabled and self._audio_cool <= 0.0 and self.state is not OrbState.OFF:
            self._audio_cool = config.AUDIO_ORB_COLOR_COOLDOWN
            self.cycle_color(from_nearest=True)

    def cycle_color(self, from_nearest=False):
        """C: top rengini (kristallerde ve kelebeklerde prizma temasını) sıradakine geçirir."""
        if self.is_crystal or self.is_butterflies:
            self.crystals.cycle_theme()
            return self.crystals.theme_index
        n = len(config.ORB_COLORS)
        if self._color_index is None and from_nearest:  # ses: mevcut renge en yakın palet renginden bir sonrakine
            pal = np.array(config.ORB_COLORS, np.float32)
            self._color_index = int(((pal - self._color) ** 2).sum(1).argmin())
        self._color_index = 0 if self._color_index is None else (self._color_index + 1) % n
        return self._color_index

    def set_enabled(self, enabled):
        self.enabled = enabled
        if not enabled:
            self._to_off()

    def toggle(self):
        self.set_enabled(not self.enabled)
        return self.enabled

    @property
    def is_portal(self):
        return self.portal and self.state is not OrbState.OFF

    @property
    def portal_charge(self):
        """0..1: FIVE_SPLAYED şarj ilerlemesi (halka 0.25 sn'de görünür); portal değilken."""
        if self.portal or self.state is not OrbState.HELD:
            return 0.0
        return min(self._portal_charge / config.ORB_PORTAL_HOLD_SECONDS, 1.0)

    def _to_off(self):
        self.portal = False
        self._portal_charge = self._portal_fist = 0.0
        self.state = OrbState.OFF
        self.holder = None
        self._open_time = 0.0
        self._ring = None
        self._blocked.clear()
        self._fist_grip = self.manual_grip = False
        self.crystals.clear()
        self.butterflies.clear()
        self.particles.clear()
        self._pose_time = 0.0
        self._victory_time = self._swarm_fist = self._vortex_time = 0.0
        self._gather_hand = self._vortex_hand = None

    @property
    def is_swarm(self):
        return self.state is OrbState.SWARM

    @property
    def is_tornado(self):
        return self.state is OrbState.TORNADO

    @property
    def is_crystal(self):
        return self.state in (OrbState.SWARM, OrbState.TORNADO)

    @property
    def is_butterflies(self):
        return self.state is OrbState.BUTTERFLIES

    @property
    def status(self):
        """HUD kapsülü yazısı (ASCII)."""
        if not self.enabled:
            return ""
        if self.gripped:
            return "ORB PASS: GRIPPED"
        if self.is_tornado:
            return "ORB PASS: CRYSTAL_TORNADO"
        if self.is_swarm:
            return "ORB PASS: CRYSTALS"
        if self.is_butterflies:
            return "ORB PASS: BUTTERFLIES"
        if self.is_portal:
            return f"ORB PASS: PORTAL_{self.state.value}"
        return "ORB PASS" if self.state is OrbState.OFF else f"ORB PASS: {self.state.value}"

    @property
    def light_source(self):
        """Çevre aydınlatması için (x, y, (B, G, R), yoğunluk); top yoksa None."""
        if self.intensity < 0.02:
            return None
        if self.is_crystal or self.is_butterflies:
            # Çevre ışığı kütle merkezini izler; yayılım arttıkça geniş çekirdeğe geçer.
            group = self.crystals if self.is_crystal else self.butterflies
            spread = min(group.spread / config.ORB_CRYSTAL_SPREAD_FULL, 1.0)
            strength = self.intensity * config.ORB_CRYSTAL_LIGHT
            if self.is_butterflies:  # dağılan sürünün boş ortasında parlak leke kalmasın
                strength *= 1.0 - config.ORB_BUTTERFLY_LIGHT_THIN * spread
            return self.pos[0], self.pos[1], self.crystals.light_color, strength, spread, 0.0
        pulse = 0.0
        if self._portal_k > 0.0:
            pulse = (config.ORB_PORTAL_PULSE_DEPTH * self._portal_k
                     * math.sin(TAU * config.ORB_PORTAL_PULSE_HZ * self._time))
        return (self.pos[0], self.pos[1], tuple(float(c) for c in self._color), self.intensity,
                self._portal_k, pulse)

    def update(self, dt, control, hands, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT)):
        """Fiziği bir adım ilerletir. hands: algılanan tüm eller (en çok ORB_MAX_HANDS)."""
        dt = min(max(dt, 0.0), 0.1)
        self._time += dt
        # Mod ayrımı: aydınlatma durumu (FIST ile kapalı ışık dahil) topu etkilemez.
        if self._color_index is not None:
            chosen = config.ORB_COLORS[self._color_index]
        else:
            theme = theme_color(control)
            chosen = theme if theme is not None else config.ORB_DEFAULT_COLOR
        target = np.array(chosen, np.float32)
        tau = config.AUDIO_ORB_COLOR_SECONDS / 3.0 if self._audio_live else 0.125
        self._color += (target - self._color) * (1.0 - math.exp(-dt / tau))

        if self.enabled:
            source = self._pose_source(dt, hands)
            if source is not None and self.particles.theme == "BUTTERFLY" and not self.is_butterflies:
                self._start_butterflies(source, frame_size)
            self.particles.update(dt, source)
            if self.is_butterflies:
                self._update_butterflies(dt, hands, frame_size, source)
            elif self.state is OrbState.OFF:
                self._try_spawn(dt, hands)
            elif self.state is OrbState.HELD:
                self._update_held(dt, hands)
            elif self.is_crystal:
                self._update_swarm(dt, hands, frame_size)
            else:
                self._update_flying(dt, hands, frame_size)
        # Yeni vuruş bu adımda tüketildi (sürü yoksa da atılır: sonradan geç tetiklenmesin).
        self._swarm_audio = (self._swarm_audio[0], False)
        self._update_portal(dt)
        goal = 1.0 if self.state is not OrbState.OFF else 0.0
        self.intensity += (goal - self.intensity) * (1.0 - math.exp(-config.ORB_FADE_HZ * dt))
        if self.state is not OrbState.OFF:
            self._trail.append(self.pos)
        elif self.intensity < 0.02:
            self._trail.clear()
        elif self._trail:
            self._trail.popleft()  # sönerken kuyruk kısalır
        if self._ring is not None:
            self._ring[2] += dt
            if self._ring[2] >= config.ORB_RING_SECONDS:
                self._ring = None

    def _update_portal(self, dt):
        """Açılma/kapanma animasyonu ve kıvılcımlar."""
        if self.portal:
            self._portal_k = min(self._portal_k + dt / config.ORB_PORTAL_OPEN_SECONDS, 1.0)
        else:
            self._portal_k = max(self._portal_k - dt / config.ORB_PORTAL_CLOSE_SECONDS, 0.0)
        if self._portal_k <= 0.0:
            self._sparks.clear()
            return
        radius = self._portal_radius()
        spin = 1.0 + min(math.hypot(*self.vel) / 900.0, 1.5)
        alive = []
        for spark in self._sparks:
            spark[4] += dt
            if spark[4] < config.ORB_PORTAL_SPARK_LIFE:
                spark[0] += spark[2] * dt
                spark[1] += spark[3] * dt
                alive.append(spark)
        self._sparks = alive
        if self.portal and self._portal_k > 0.3:
            # Çeperden teğet yönde savrulur; hedef sayıya yetişecek hızda doğar.
            want = config.ORB_PORTAL_SPARKS - len(self._sparks)
            for _ in range(max(0, min(want, int(config.ORB_PORTAL_SPARKS * dt / config.ORB_PORTAL_SPARK_LIFE) + 1))):
                angle = float(self._rng.uniform(0, TAU))
                rx, ry = math.cos(angle), math.sin(angle)
                tangent = float(self._rng.uniform(110, 200)) * config.UI_SCALE * spin
                outward = float(self._rng.uniform(15, 55)) * config.UI_SCALE
                self._sparks.append([
                    self.pos[0] + rx * radius * 0.88, self.pos[1] + ry * radius * 0.88,
                    -ry * tangent + rx * outward, rx * tangent + ry * outward, 0.0,
                ])

    def _portal_radius(self):
        t = self._portal_k
        e = t * t * (3.0 - 2.0 * t)
        return config.ORB_RADIUS + (config.ORB_PORTAL_RADIUS - config.ORB_RADIUS) * e

    def _try_spawn(self, dt, hands):
        opener = next((h for h in hands if h.hand_id is not None and h.pose in OPEN_POSES), None)
        if opener is None:
            self._open_time = 0.0
            self._wait_release = False
            return
        if self._wait_release:
            return
        self._open_time += dt
        if self._open_time >= config.ORB_SPAWN_HOLD:
            self._open_time = 0.0
            self.pos = opener.center
            self.vel = (0.0, 0.0)
            self.state, self.holder, self._lost = OrbState.HELD, opener.hand_id, 0.0
            self._reset_hold()
            self._trail.clear()
            self._ring = [self.pos[0], self.pos[1], 0.0]

    def _reset_hold(self):
        self._fist_time = self._open_held = 0.0
        self._held_velocity = (0.0, 0.0)
        self._fist_grip = self.manual_grip = False
        self._portal_charge = self._portal_fist = 0.0
        self._victory_time = 0.0
        self._throw_ready = self._time + config.ORB_CATCH_GRACE

    def _throw(self, velocity):
        """HELD -> FLYING: top elden verilen hız vektörüyle ayrılır, fırlatan ele engel konur."""
        speed = math.hypot(*velocity)
        scale = min(1.0, config.ORB_MAX_SPEED / max(speed, 1e-6))
        self.vel = (velocity[0] * scale, velocity[1] * scale)
        self.state = OrbState.FLYING
        if self.holder is not None:
            self._blocked[self.holder] = self._time + config.ORB_THROW_COOLDOWN_SEC
        self.holder = None
        self.throws += 1

    def _update_held(self, dt, hands):
        hand = next((h for h in hands if h.hand_id == self.holder), None)
        if hand is None:
            # Tutan kimlik kaybolduysa, topa yetişen başka bir el (yeniden bulunan el) devralır.
            hand = next((h for h in hands if h.hand_id is not None and
                         math.hypot(h.center[0] - self.pos[0], h.center[1] - self.pos[1])
                         <= config.ORB_CATCH_RADIUS), None)
            if hand is not None:
                self.holder = hand.hand_id
        if hand is None:
            # Hızlı savurmada hareket bulanıklığı eli kaybettirir: momentum korunur, top son hızla fırlar.
            if self.manual_grip:
                return  # L ile kilitli top el dönene kadar yerinde bekler
            if (math.hypot(*self._held_velocity) > config.ORB_LOSS_THROW_SPEED
                    and not self._fist_grip and self._time >= self._throw_ready):
                self._throw(self._held_velocity)
                return
            self._lost += dt
            if self._lost >= config.ORB_HAND_LOST_SECONDS:
                self.state, self.holder, self.vel = OrbState.FLYING, None, (0.0, 0.0)
            return
        self._lost = 0.0
        cx, cy = hand.center
        follow = 1.0 - math.exp(-config.ORB_FOLLOW_HZ * dt)
        self.pos = (self.pos[0] + (cx - self.pos[0]) * follow, self.pos[1] + (cy - self.pos[1]) * follow)
        self._held_velocity = hand.velocity
        self._update_portal_hold(dt, hand)
        if hand.pose is Gesture.VICTORY and not self.gripped:
            self._victory_time += dt
            if self._victory_time >= config.ORB_CRYSTAL_HOLD_SECONDS:
                self._start_swarm()
                return
        else:
            self._victory_time = 0.0
        # Kararlı yumruk topu avuca kilitler; kısa süreli kapanma (bulanıklık) sayılmaz.
        if self.portal:
            pass  # portal formunda yumruk kilitlemez, portalı kapatır (_update_portal_hold)
        elif hand.pose is Gesture.FIST:
            self._fist_time += dt
            self._open_held = 0.0
            if self._fist_time >= config.ORB_GRIP_FIST_SECONDS:
                self._fist_grip = True
        else:
            self._fist_time = 0.0
            self._open_held += dt
            if self._open_held >= config.ORB_GRIP_RELEASE_SECONDS:
                self._fist_grip = False
        if self.gripped:
            return  # kilitliyken hız ne olursa olsun fırlamaz
        if (math.hypot(*hand.velocity) >= config.ORB_THROW_SPEED_THRESHOLD
                and self._time >= self._throw_ready):
            self._throw(hand.velocity)  # avuç yan dönse, parmak sayısı düşse de hız yeter

    def _drop_orb(self):
        """Topa ait her şeyi bırakır (portal, kilit, tutan el, kuyruk); durumu çağıran belirler."""
        self.portal = False
        self._portal_k = 0.0
        self._sparks.clear()
        self._portal_charge = self._portal_fist = 0.0
        self.manual_grip = self._fist_grip = False
        self.holder, self.vel = None, (0.0, 0.0)
        self._swarm_fist = self._victory_time = 0.0
        self._gather_hand = None

    def _start_swarm(self):
        """HELD/PORTAL_HELD -> SWARM: topun merkezinden halka ve radyal kristal patlaması."""
        self._drop_orb()
        self.crystals.burst(self.pos)
        self.state = OrbState.SWARM
        self._ring = [self.pos[0], self.pos[1], 0.0]

    # ---- Kelebekler ----

    def _pose_source(self, dt, hands):
        """Kelebek pozu yeterince sürdüyse (iki başparmağın ortası, parmak uçları); yoksa None.

        Kristal sürüsü ve hortumda poz yok sayılır: orada iki açık el hortumu yönlendirir.
        """
        pair = None if self.is_crystal else next(
            (pair for pair in combinations(hands, 2) if is_butterfly(pair, [hand.pose for hand in pair])), None)
        if pair is None:
            self._pose_time, self._pose_block = 0.0, False
            return None
        if self.state is OrbState.OFF:
            self._open_time, self._wait_release = 0.0, True  # pozun açık elleri top doğurmasın
        self._pose_time += dt
        if self._pose_block or self._pose_time < config.ORB_BUTTERFLY_HOLD_SECONDS and not self.is_butterflies:
            return None
        x, y = (pair[0].points[THUMB_TIP] + pair[1].points[THUMB_TIP]) / 2
        return (float(x), float(y)), [tuple(map(float, hand.points[tip])) for hand in pair for tip in _FINGERTIPS]

    def _start_butterflies(self, source, frame_size):
        """OFF/HELD/FLYING -> BUTTERFLIES: varsa top, başparmakların arasında kelebeklere dönüşür."""
        self._drop_orb()
        self._trail.clear()
        self.butterflies.begin(source, frame_size)
        self.state, self.pos = OrbState.BUTTERFLIES, source[0]
        self._ring = [*self.pos, 0.0]

    def _update_butterflies(self, dt, hands, frame_size, source):
        flock = self.butterflies
        self.crystals.advance_palette(dt)  # tema ve renk geçişi kristal sürüsüyle ortaktır
        snapper = next((hand for hand in hands if hand.snapped), None)
        if snapper is not None:
            self._shatter_butterflies(snapper)
            return
        flock.update(dt, source, frame_size)
        follow = 1.0 - math.exp(-dt / 0.15)  # yeni doğan kelebek çevre ışığını sıçratmaz
        self.pos = tuple(p + (c - p) * follow for p, c in zip(self.pos, flock.centroid))

    def _shatter_butterflies(self, hand):
        """Şıklatma: her kelebek olduğu yerde kristallere ayrılır; gerisi mevcut SWARM zinciridir."""
        flock = self.butterflies
        self.crystals.shatter_from(flock.pos[:flock.count], flock.vel[:flock.count])
        flock.clear()
        self._drop_orb()
        self.state = OrbState.SWARM
        self._vortex_time = 0.0
        self._fist_block = self._time + config.ORB_BUTTERFLY_FIST_GRACE
        self._ring = [*hand.center, 0.0]

    @staticmethod
    def _guide(hands, holder=None):
        """Sürüyü yönlendiren nokta: INDEX ucu (uzanmışsa) yoksa avuç merkezi; el yoksa None."""
        if not hands:
            return None, (0.0, 0.0)
        hand = next((h for h in hands if h.hand_id == holder), hands[0]) if holder is not None else hands[0]
        reach = getattr(hand, "reach", None)
        if reach is not None and len(reach) and reach[0] > config.FINGER_OPEN_MARGIN:
            tip = hand.points[8]
            return (float(tip[0]), float(tip[1])), hand.velocity
        return hand.center, hand.velocity

    def _update_swarm(self, dt, hands, frame_size):
        crystals = self.crystals
        bass, new_beat = self._swarm_audio
        gather_point = None
        if crystals.gathering:
            hand = next((h for h in hands if h.hand_id == self._gather_hand), None)
            gather_point = hand.center if hand is not None else None
            crystals.update(dt, None, (0.0, 0.0), frame_size, bass, new_beat, gather_point)
            self.pos = crystals.centroid
            if crystals.gather_done:
                at = crystals._gather_to
                self.pos, self.vel = at, (0.0, 0.0)
                self.state, self.holder, self._lost = OrbState.HELD, self._gather_hand, 0.0
                self._reset_hold()
                crystals.clear()
                self._ring = [at[0], at[1], 0.0]
            return
        fist = next((h for h in hands if h.pose is Gesture.FIST and h.hand_id is not None), None)
        if self._time < self._fist_block:
            fist = None  # şıklatan el yumruk gibi kapanır: kristaller hemen toplanmasın
        if self.is_tornado:
            self._update_tornado(dt, hands, frame_size, fist)
            return
        if fist is None:
            splay = next((h for h in hands if getattr(h, "is_five_splayed", False) and h.hand_id is not None), None)
            self._vortex_time = self._vortex_time + dt if splay is not None else 0.0
            if splay is not None and self._vortex_time >= config.ORB_VORTEX_HOLD_SECONDS:
                self._start_tornado(splay)
                return
        else:
            self._vortex_time = 0.0
        if fist is not None:
            self._swarm_fist += dt
            if self._swarm_fist >= config.ORB_CRYSTAL_GATHER_FIST_SECONDS:
                self._gather_hand = fist.hand_id
                crystals.begin_gather(fist.center)
                self._swarm_fist = 0.0
        else:
            self._swarm_fist = 0.0
        target, velocity = self._guide(hands)
        crystals.update(dt, target, velocity, frame_size, bass, new_beat)
        self.pos = crystals.centroid

    def _start_tornado(self, hand):
        """SWARM -> TORNADO: parçalar ~0.35 sn'de avucun üzerindeki huni yörüngelerine çekilir."""
        self.state = OrbState.TORNADO
        self._vortex_hand = hand.hand_id
        self._vortex_time = self._victory_time = self._swarm_fist = 0.0
        self.crystals.begin_tornado(hand.center)

    def _update_tornado(self, dt, hands, frame_size, fist):
        crystals = self.crystals
        bass, new_beat = self._swarm_audio
        if fist is not None:  # FIST 0.35 sn: mevcut toplanma yolu -> HELD
            self._swarm_fist += dt
            if self._swarm_fist >= config.ORB_CRYSTAL_GATHER_FIST_SECONDS:
                self._gather_hand = fist.hand_id
                crystals.begin_gather(fist.center)
                self._swarm_fist = 0.0
                self.state = OrbState.SWARM  # toplanma SWARM yolunda yürür (bitince HELD)
                self._vortex_hand = None
                return
        else:
            self._swarm_fist = 0.0
        # Taban = hortumu başlatan el (kimlikle); diğer el hedef. Başlatan kaybolursa kalan ele devir.
        hand = next((h for h in hands if h.hand_id is not None and h.hand_id == self._vortex_hand), None)
        if hand is None and hands:
            hand = hands[0]
            self._vortex_hand = hand.hand_id
        top = None
        if hand is not None:
            other = next((h for h in hands if h is not hand), None)
            if other is not None:
                top = other.center
        victory = next((h for h in hands if h.pose is Gesture.VICTORY and h.hand_id is not None), None)
        if victory is not None:  # VICTORY 0.35 sn: teğetsel hızlarla dışa fırla -> SWARM
            self._victory_time += dt
            if self._victory_time >= config.ORB_VORTEX_HOLD_SECONDS:
                crystals.end_tornado()
                self.state = OrbState.SWARM
                self._victory_time = self._vortex_time = 0.0
                self._vortex_hand = None
                self._ring = [self.pos[0], self.pos[1], 0.0]
                self.pos = crystals.centroid
                return
        else:
            self._victory_time = 0.0
        crystals.update(dt, hand.center if hand is not None else None,
                        hand.velocity if hand is not None else (0.0, 0.0), frame_size, bass, new_beat, None, top)
        self.pos = crystals.centroid

    def _update_portal_hold(self, dt, hand):
        """HELD: FIVE_SPLAYED + yavaş el 0.8 sn -> PORTAL; portalda 0.25 sn FIST -> küçük top."""
        slow = math.hypot(*hand.velocity) < config.ORB_PORTAL_MAX_SPEED
        if self.portal:
            if hand.pose is Gesture.FIST:
                self._portal_fist += dt
                if self._portal_fist >= config.ORB_PORTAL_FIST_SECONDS:
                    self.portal = False
                    self._portal_fist = 0.0
                    self._fist_time = config.ORB_GRIP_FIST_SECONDS  # HELD/GRIPPED'a döner
                    self._fist_grip = True
            else:
                self._portal_fist = 0.0
            return
        if (getattr(hand, "is_five_splayed", False) and slow and not self.gripped):
            self._portal_charge += dt
            if self._portal_charge >= config.ORB_PORTAL_HOLD_SECONDS:
                self.portal = True
                self._portal_charge = 0.0
                self._portal_fist = 0.0
        else:
            self._portal_charge = 0.0  # hızlanma veya bozulan poz: şarj sıfırlanır

    def _update_flying(self, dt, hands, frame_size):
        previous = self.pos
        x, y = previous[0] + self.vel[0] * dt, previous[1] + self.vel[1] * dt
        vx, vy = self.vel
        damping = config.ORB_DAMPING ** (dt * 30.0)
        vx, vy = vx * damping, vy * damping
        # Kenarlardan elastik sekme (top yarıçapı içeride kalır)
        r = self._portal_radius() * (0.8 if self.portal else 1.0)
        w, h = frame_size
        if x < r:
            x, vx = 2 * r - x, abs(vx)
        elif x > w - r:
            x, vx = 2 * (w - r) - x, -abs(vx)
        if y < r:
            y, vy = 2 * r - y, abs(vy)
        elif y > h - r:
            y, vy = 2 * (h - r) - y, -abs(vy)
        x, y = min(max(x, r), w - r), min(max(y, r), h - r)
        if math.hypot(vx, vy) < 6.0:
            vx = vy = 0.0
        self.pos, self.vel = (x, y), (vx, vy)

        best, best_gap = None, config.ORB_CATCH_RADIUS
        for hand in hands:
            if hand.hand_id is None or self._blocked.get(hand.hand_id, -1.0) > self._time:
                continue  # fırlatan elin geri yakalama engeli sürüyor
            gap = _segment_distance(hand.center, previous, self.pos)
            if gap <= best_gap:
                best, best_gap = hand, gap
        if best is not None:
            self.state, self.holder, self._lost = OrbState.HELD, best.hand_id, 0.0
            self._reset_hold()
            self.vel = (0.0, 0.0)
            self._ring = [x, y, 0.0]
            self.catches += 1
        for hand_id in [k for k, until in self._blocked.items() if until <= self._time]:
            del self._blocked[hand_id]

    # ---- Çizim ----

    def draw(self, frame, audio=None):
        """Parlama, kuyruk, çekirdek ve yakalama halkasını uint8 ROI toplamasıyla çizer."""
        self.particles.draw(frame)
        k = self.intensity
        if k < 0.02:
            return
        color = tuple(float(c) for c in self._color)
        if self.is_crystal:
            self.crystals.draw(frame, color, k, audio)
            if self._ring is not None:
                self._draw_ring(frame, color)
            return
        if self.is_butterflies:
            self.butterflies.draw(frame, self.crystals.palette, k, audio, self.crystals.lively)
            if self._ring is not None:
                self._draw_ring(frame, color)
            return
        n = len(self._trail)
        for index, (x, y) in enumerate(self._trail):  # eskiden yeniye: sönük ve küçük -> parlak
            bucket = min(int(index * len(self._dots) / max(n, 1)), len(self._dots) - 1)
            strength = k * 0.75 * ((index + 1) / max(n, 1)) ** 1.6
            self._add(frame, self._dots[bucket], x, y, color, strength)
        x, y = self.pos
        e = self._portal_k * self._portal_k * (3.0 - 2.0 * self._portal_k)
        self._add(frame, self._glow, x, y, color, k * (1.0 - 0.55 * e))
        white = tuple(0.85 * 255.0 + 0.15 * c for c in color)
        self._add(frame, self._core, x, y, white, k)
        if self._portal_k > 0.0:
            self._draw_portal(frame, color, k)
        elif self.portal_charge > config.ORB_PORTAL_RING_START / config.ORB_PORTAL_HOLD_SECONDS:
            self._draw_charge(frame, color, k)
        if self._ring is not None:
            self._draw_ring(frame, color)

    def _draw_charge(self, frame, color, k):
        """0.25-0.80 sn arası topun etrafında ince, dönen dolum halkası."""
        start = config.ORB_PORTAL_RING_START
        progress = (self._portal_charge - start) / (config.ORB_PORTAL_HOLD_SECONDS - start)
        radius = int(config.ORB_GLOW_RADIUS * 0.72)
        half = radius + 6
        mask = np.zeros((2 * half + 1, 2 * half + 1), np.uint8)
        center = (half, half)
        cv2.circle(mask, center, radius, 60, 1, cv2.LINE_AA)
        begin = math.degrees(self._time * 5.0)
        cv2.ellipse(mask, center, (radius, radius), 0, begin, begin + 360.0 * min(progress, 1.0), 255,
                    max(1, round(2 * config.UI_SCALE)), cv2.LINE_AA)
        bright = tuple(0.55 * 255.0 + 0.45 * c for c in color)
        self._add(frame, cv2.merge([mask] * 3), self.pos[0], self.pos[1], bright, k)

    def _halo(self, size):
        sprite = self._halo_cache.get(size)
        if sprite is None:
            sprite = cv2.resize(self._portal_halo, (size, size), interpolation=cv2.INTER_LINEAR)
            if len(self._halo_cache) > 24:
                self._halo_cache.clear()
            self._halo_cache[size] = sprite
        return sprite

    def _draw_portal(self, frame, color, k):
        """Portal: dış hale, ters dönen iki kesikli/dalgalı halka ve teğet kıvılcımlar.

        Yalnızca portalın kendi kutusunda (~230x230) uint8 maske ve toplama ile çizilir.
        """
        t = self._portal_k
        radius = self._portal_radius()
        scale = radius / config.ORB_PORTAL_RADIUS
        x, y = self.pos
        strength = k * t
        halo_size = int(self._portal_halo.shape[0] * scale) | 1
        if halo_size >= 9:
            self._add(frame, self._halo(halo_size), x, y, color, strength)
        half = int(config.ORB_PORTAL_RADIUS * 1.35)
        size = 2 * half + 1
        ring_a = np.zeros((size, size), np.uint8)
        ring_b = np.zeros((size, size), np.uint8)
        spark = np.zeros((size, size), np.uint8)
        spin = 1.0 + min(math.hypot(*self.vel) / 900.0, 1.5)
        thick = max(1, round(3 * config.UI_SCALE * max(scale, 0.4)))
        self._dashed_ring(ring_a, half, radius * 0.90, 0.07, 6, self._time * 1.7 * spin, 9, 0.62, thick)
        self._dashed_ring(ring_b, half, radius * 0.62, 0.10, 4, -self._time * 2.6 * spin, 6, 0.70, thick)
        for sx, sy, _, _, age in self._sparks:
            lx, ly = int(sx - x) + half, int(sy - y) + half
            if 1 <= lx < size - 1 and 1 <= ly < size - 1:
                fade = 1.0 - age / config.ORB_PORTAL_SPARK_LIFE
                cv2.circle(spark, (lx, ly), 1 if fade < 0.5 else 2, int(255 * fade), -1, cv2.LINE_AA)
        ring_a = cv2.add(ring_a, cv2.GaussianBlur(ring_a, (9, 9), 0))  # çevresine yumuşak ışıma
        ring_b = cv2.add(ring_b, cv2.GaussianBlur(ring_b, (7, 7), 0))
        bright = tuple(0.45 * 255.0 + 0.55 * c for c in color)  # dış halka: renk, parlatılmış
        white = (255.0, 245.0, 225.0)  # iç halka: beyaz-sıcak kontrast
        hot = (255.0, 250.0, 240.0)
        for mask, tone in ((ring_a, bright), (ring_b, white), (spark, hot)):
            self._add(frame, cv2.merge([mask] * 3), x, y, tone, strength)

    @staticmethod
    def _dashed_ring(mask, half, radius, wave, lobes, phase, dashes, duty, thickness):
        """Dalgalı, kesikli halka: yarıçap lobes kadar dalgalanır, 'dashes' parçaya bölünür."""
        step = TAU / dashes
        for d in range(dashes):
            a0 = phase + d * step
            angles = np.linspace(a0, a0 + step * duty, 7)
            rad = radius * (1.0 + wave * np.sin(lobes * angles + phase * 1.5))
            pts = np.stack([half + rad * np.cos(angles), half + rad * np.sin(angles)], 1)
            cv2.polylines(mask, [np.round(pts).astype(np.int32)], False, 255, thickness, cv2.LINE_AA)

    def _draw_ring(self, frame, color):
        cx, cy, age = self._ring
        t = min(age / config.ORB_RING_SECONDS, 1.0)
        radius = config.ORB_CATCH_RADIUS * (0.3 + 0.85 * (1.0 - (1.0 - t) ** 2))  # hızlı açılıp yavaşlar
        height, width = frame.shape[:2]
        half = int(radius) + 8
        x1, y1 = max(int(cx) - half, 0), max(int(cy) - half, 0)
        x2, y2 = min(int(cx) + half + 1, width), min(int(cy) + half + 1, height)
        if x2 <= x1 or y2 <= y1:
            return
        ring = np.zeros((y2 - y1, x2 - x1), np.uint8)
        thickness = max(1, round(config.UI_SCALE * (2 + 5 * (1.0 - t))))
        cv2.circle(ring, (int(cx) - x1, int(cy) - y1), int(radius), 255, thickness, cv2.LINE_AA)
        ring = cv2.GaussianBlur(ring, (5, 5), 0)
        fade = (1.0 - t) ** 1.5
        bright = tuple(0.5 * 255.0 + 0.5 * c for c in color)
        area = frame[y1:y2, x1:x2]
        tone = cv2.multiply(cv2.merge([ring] * 3), (bright[0] * fade, bright[1] * fade, bright[2] * fade, 0.0),
                            scale=1.0 / 255.0)
        cv2.add(area, tone, dst=area)

    @staticmethod
    def _add(frame, sprite, x, y, color, strength):
        """Sprite'ı (x, y) merkezli, yalnızca kendi kutusunda ışık gibi (toplama) ekler."""
        if strength < 0.01:
            return
        height, width = frame.shape[:2]
        sh, sw = sprite.shape[:2]
        left, top = int(x) - sw // 2, int(y) - sh // 2
        x1, y1 = max(left, 0), max(top, 0)
        x2, y2 = min(left + sw, width), min(top + sh, height)
        if x2 <= x1 or y2 <= y1:
            return
        area = frame[y1:y2, x1:x2]
        part = sprite[y1 - top:y2 - top, x1 - left:x2 - left]
        tone = cv2.multiply(part, (color[0] * strength, color[1] * strength, color[2] * strength, 0.0),
                            scale=1.0 / 255.0)
        cv2.add(area, tone, dst=area)
