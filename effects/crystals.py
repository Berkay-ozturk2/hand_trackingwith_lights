"""Kristal sürüsü: serbest sürü, hortum ve iki el arası köprü (fizik ve çizim)."""

import math

import cv2
import numpy as np

import config

from .common import TAU

_FACETS = {
    4: ([[0, 1, 2], [0, 2, 3]],),
    5: ([[0, 1, 2], [0, 2, 3, 4]], [[0, 1, 2], [0, 2, 3], [0, 3, 4]]),
    6: ([[0, 1, 2], [0, 2, 3, 4], [0, 4, 5]],),
}
_LIGHT_DIR = np.array([-0.55, -0.835], np.float32)  # ışığın geldiği yön (sol-üst)


def _shard(rng, m):
    """m köşeli, keskin açılı, asimetrik ve uzatılmış kırık cam parçası (birim uzayda köşeler)."""
    ang = np.arange(m) * TAU / m + rng.uniform(0, TAU) + rng.uniform(-0.38, 0.38, m) * TAU / m
    ang.sort()
    rad = rng.uniform(0.5, 1.2, m)
    rad[rng.integers(0, m)] = 1.35  # tek keskin uç
    pts = np.stack([np.cos(ang) * rad, np.sin(ang) * rad], 1)
    th = rng.uniform(0, math.pi)
    u = np.array([math.cos(th), math.sin(th)])
    pts = pts + np.outer(pts @ u * (rng.uniform(1.0, 1.8) - 1.0), u)  # u ekseninde uzat
    return (pts * (1.5 / np.sqrt((pts ** 2).sum(1)).max())).astype(np.float32)


class CrystalSwarm:
    """Kristal Sürüsü: elin yönlendirdiği holografik kırık cam parçaları (numpy ile vektörel fizik).

    3 katman: (1) 1/4 ölçekli yumuşak katman: arka plan bokeh/prizma tozu, kristal parlamaları ve
    ön plan bulanık büyük parçalar tek GaussianBlur ile; (2) net katman: yarı saydam fasetler,
    kromatik (camgöbeği/fuşya) kenarlar, specular çizgi ve glint noktaları. İki katman da tek bir
    ROI'de eklemeli (additive) olarak kareye bindirilir.
    """

    def __init__(self):
        n, s = config.ORB_CRYSTAL_COUNT, config.UI_SCALE
        rng = np.random.default_rng(11)
        self._rng = rng
        self.n = n
        self.pos = np.zeros((n, 2), np.float32)
        self.vel = np.zeros((n, 2), np.float32)
        low, high = config.ORB_CRYSTAL_SIZE
        self.size = rng.uniform(low, high, n).astype(np.float32) * s
        self.angle = rng.uniform(0, TAU, n).astype(np.float32)
        self.spin = rng.uniform(-5.0, 5.0, n).astype(np.float32)
        self.orbit_r = rng.uniform(35, 140, n).astype(np.float32) * s
        self.orbit_phase = rng.uniform(0, TAU, n).astype(np.float32)
        self.orbit_w = (rng.uniform(1.2, 2.4, n) * rng.choice([-1.0, 1.0], n)).astype(np.float32)
        self.tint = np.arange(n) % 3
        # Kırık cam geometrisi: 4-6 köşe, 2-3 üçgen/dörtgen faset
        self.nv = rng.integers(4, 7, n)
        self.sides = self.nv
        self.shape = np.zeros((n, 6, 2), np.float32)
        self._fac_owner, self._fac_idx = [], []
        for i in range(n):
            m = int(self.nv[i])
            pts = _shard(rng, m)
            self.shape[i, :m] = pts
            self.shape[i, m:] = pts[0]  # dolgu köşeleri: sıfır uzunlukta kenar
            options = _FACETS[m]
            for idx in options[int(rng.integers(0, len(options)))]:
                self._fac_owner.append(i)
                self._fac_idx.append(np.array(idx))
        self._fac_owner = np.array(self._fac_owner)
        self._fac_phase = rng.uniform(0, TAU, (len(self._fac_owner), 3)).astype(np.float32)
        self._chroma_phase = rng.uniform(0, TAU, n).astype(np.float32)
        self._glint_phase = rng.uniform(0, TAU, n).astype(np.float32)
        self._glint_vertex = (rng.integers(0, 6, n) % self.nv)
        # Arka plan bokeh tozu
        m = config.CRYSTAL_DUST_COUNT
        lo, hi = config.CRYSTAL_DUST_SIZE
        self.d_pos = np.zeros((m, 2), np.float32)
        self.d_vel = np.zeros((m, 2), np.float32)
        self.d_size = rng.uniform(lo, hi, m).astype(np.float32) * s
        self.d_off = (rng.normal(0, 1, (m, 2)) * np.array([1.0, 0.8]) * 120.0 * s).astype(np.float32)
        self.d_phase = rng.uniform(0, TAU, m).astype(np.float32)
        self.d_depth = rng.uniform(0.3, 1.0, m).astype(np.float32)
        self.d_col = np.arange(m) % 4  # primary, secondary, accent, specular
        # Kameraya en yakın birkaç toz: net katmanda küçük parlak çekirdek alır
        self._d_near = np.argsort(-self.d_depth)[:config.CRYSTAL_DUST_CORES]
        # Ön plan bulanık kristaller
        f = config.CRYSTAL_FG_COUNT
        lo, hi = config.CRYSTAL_FG_SIZE
        self.f_size = rng.uniform(lo, hi, f).astype(np.float32) * s
        self.f_shape = np.zeros((f, 5, 2), np.float32)
        for i in range(f):
            pts = _shard(rng, 4 + (i % 2))
            self.f_shape[i, :len(pts)] = pts
            self.f_shape[i, len(pts):] = pts[0]
        self.f_nv = np.array([4 + (i % 2) for i in range(f)])
        self.f_pos = np.zeros((f, 2), np.float32)
        self.f_vel = np.zeros((f, 2), np.float32)
        self.f_drift = (rng.uniform(-1, 1, (f, 2)) * np.array([150.0, 90.0]) * s).astype(np.float32)
        self.f_angle = rng.uniform(0, TAU, f).astype(np.float32)
        self.f_spin = rng.uniform(-1.4, 1.4, f).astype(np.float32)
        # Palet
        self.theme_index = int(config.CRYSTAL_THEME_DEFAULT)
        n_all = n + config.CRYSTAL_DUST_COUNT + config.CRYSTAL_FG_COUNT
        self.tornado = False
        self._tb = 0.0
        self._anchor = np.zeros(2, np.float32)
        self._t_h = rng.uniform(0, 1, n_all).astype(np.float32)
        self._t_th = rng.uniform(0, TAU, n_all).astype(np.float32)
        self._t_rj = rng.uniform(0.8, 1.15, n_all).astype(np.float32)
        self._t_w = rng.uniform(0.9, 1.1, n_all).astype(np.float32)
        self._t_rise = rng.uniform(0.8, 1.2, n_all).astype(np.float32)
        self._t_start = np.zeros((n_all, 2), np.float32)
        self._t_prev = np.zeros((n_all, 2), np.float32)
        self._t_vel = np.zeros((n_all, 2), np.float32)
        self._t_kick = 0.0
        self._t_bass = 0.0
        self._z = np.zeros(n_all, np.float32)
        self._vscale = np.ones(n_all, np.float32)  # boyut çarpanı (derinlik): [kristal | toz | ön plan]
        self._vbright = np.ones(n_all, np.float32)  # parlaklık çarpanı (derinlik)
        self._t_rj[n:n + config.CRYSTAL_DUST_COUNT] = rng.uniform(0.97, 1.07, config.CRYSTAL_DUST_COUNT)  # toz huni çeperinde
        self._topP = np.zeros(2, np.float32)
        self._lagB = np.zeros(2, np.float32)
        self._len = float(config.ORB_VORTEX_HEIGHT)
        self._dirv = np.array([0.0, -1.0], np.float32)
        self._bend = np.zeros(2, np.float32)
        self._rib_phase = 0.0
        self._layer_buf = None  # tam çözünürlük katmanı için yeniden kullanılan tampon
        self._coarse = False  # ışıma katmanı 1/6 ölçekte mi (yalnızca uzun köprü)
        self._bridge = 0.0   # 0 = genişleyen huni, 1 = genişleyip daralan köprü
        self._two = 0.0      # iki el kilidi (0..1, yumuşak)
        self._boost = 0.0
        self._pulse = 1.0
        self._wave_t = None
        self._vfront = np.ones(n_all, bool)
        self.lively = False  # BEAT stili: mid/treble tepkisi daha canlı
        self._pal = self._theme_target()
        self.active = False
        self.gathering = False
        self.gather_done = False
        self._gather_t = 0.0
        self._gather_to = (0.0, 0.0)
        self._launch = 0.0
        self._dlaunch = 0.0
        self._cool = 0.0
        self._time = 0.0

    # ---- Tema ----

    def _theme_target(self):
        return np.array(config.CRYSTAL_THEMES[self.theme_index][1:5], np.float32)

    @property
    def theme_name(self):
        return config.CRYSTAL_THEMES[self.theme_index][0]

    def cycle_theme(self):
        self.theme_index = (self.theme_index + 1) % len(config.CRYSTAL_THEMES)
        return self.theme_name

    @property
    def light_color(self):
        """Çevre aydınlatmasının rengi: yumuşatılmış paletten (BGR)."""
        p = self._pal
        return tuple(float(v) for v in 0.6 * p[0] + 0.25 * p[1] + 0.15 * p[2])

    # ---- Yaşam döngüsü ----

    def clear(self):
        self.tornado = False
        self._vfront[:] = True
        self._z[:] = 0.0
        self._vscale[:] = 1.0
        self._vbright[:] = 1.0
        self.active = self.gathering = self.gather_done = False
        self._launch = self._dlaunch = self._cool = 0.0

    def burst(self, origin, color=None):
        """Topun merkezinden radyal patlama; toz ve ön plan parçaları aynı hız alanıyla savrulur."""
        lo, hi = config.ORB_CRYSTAL_BURST_SPEED
        o = np.asarray(origin, np.float32)
        s = config.UI_SCALE
        theta = self._rng.uniform(0, TAU, self.n)
        speed = self._rng.uniform(lo, hi, self.n) * s
        self.pos[:] = o + np.stack([np.cos(theta), np.sin(theta)], 1) * 6.0
        self.vel[:] = np.stack([np.cos(theta) * speed, np.sin(theta) * speed], 1)
        m = len(self.d_pos)
        td = self._rng.uniform(0, TAU, m)
        sd = self._rng.uniform(lo, hi, m) * s * (0.6 + 0.6 * self.d_depth)
        self.d_pos[:] = o
        self.d_vel[:] = np.stack([np.cos(td) * sd, np.sin(td) * sd], 1)
        tf = self._rng.uniform(0, TAU, len(self.f_pos))
        sf = self._rng.uniform(lo, hi, len(self.f_pos)) * s * 1.1
        self.f_pos[:] = o
        self.f_vel[:] = np.stack([np.cos(tf) * sf, np.sin(tf) * sf], 1)
        self.tornado = False
        self.active, self.gathering, self.gather_done = True, False, False
        self._launch = 0.35  # patlama sırasında yay çekimi zayıf: önce saçılır
        self._dlaunch = 0.6
        self._cool = 0.0

    def begin_gather(self, point):
        if self.active and not self.gathering:
            self.tornado = False
            self.gathering, self.gather_done, self._gather_t = True, False, 0.0
            self._gather_to = (float(point[0]), float(point[1]))

    @property
    def centroid(self):
        return (float(self.pos[:, 0].mean()), float(self.pos[:, 1].mean()))

    @property
    def spread(self):
        c = self.pos.mean(axis=0)
        return float(np.sqrt(((self.pos - c) ** 2).sum(1)).mean())

    # ---- Hortum ----

    def _all_pos(self):
        return np.concatenate([self.pos, self.d_pos, self.f_pos], 0)

    def _set_all_pos(self, p):
        n, m = self.n, len(self.d_pos)
        self.pos[:], self.d_pos[:], self.f_pos[:] = p[:n], p[n:n + m], p[n + m:]

    def begin_tornado(self, anchor):
        """Sürü -> hortum: mevcut kristal, toz ve ön plan parçaları kaybolmadan huni yörüngelerine çekilir."""
        if not self.active or self.gathering or self.tornado:
            return
        a = np.asarray(anchor, np.float32)
        allp = self._all_pos()
        d = allp - a
        self._t_th = np.arctan2(d[:, 1], d[:, 0]).astype(np.float32)
        self._t_start = allp.copy()
        self._t_prev = allp.copy()
        self._t_vel = np.concatenate([self.vel, self.d_vel, self.f_vel], 0).astype(np.float32)
        self._anchor = a.copy()
        self._lagB = a.copy()
        self._topP = a + np.array([0.0, -config.ORB_VORTEX_HEIGHT], np.float32)
        self._len = float(config.ORB_VORTEX_HEIGHT)
        self._dirv = np.array([0.0, -1.0], np.float32)
        self._bend[:] = 0.0
        self._bridge = self._two = 0.0
        self._boost, self._wave_t = 0.0, None
        self._tb, self.tornado = 0.0, True
        self._t_kick = 0.0

    def end_tornado(self):
        """Hortum -> serbest sürü: parçalar o anki teğetsel hızlarıyla dışa fırlar."""
        if not self.tornado:
            return
        self.tornado = False
        v = self._t_vel.copy()
        rad = self._all_pos() - self._anchor
        rad /= np.sqrt((rad ** 2).sum(1))[:, None] + 1e-3
        v += rad * config.ORB_VORTEX_FLING_RADIAL
        n, m = self.n, len(self.d_pos)
        self.vel[:], self.d_vel[:], self.f_vel[:] = v[:n], v[n:n + m], v[n + m:]
        self._launch, self._dlaunch, self._cool = 0.5, 0.6, 0.35

    @staticmethod
    def _smooth(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def _update_tornado(self, dt, target, frame_size, bass, new_beat, hand_vel=None, top=None):
        cfg = config
        if target is not None:
            self._anchor += (np.asarray(target, np.float32) - self._anchor) * (1.0 - math.exp(-dt / cfg.ORB_VORTEX_ANCHOR_TAU))
        # Eksen: tek elde dikey boy; iki elde başlatan el taban, diğer el hedef (boy ve eğim canlı)
        if top is not None:
            self._topP += (np.asarray(top, np.float32) - self._topP) * (1.0 - math.exp(-dt / cfg.ORB_VORTEX_ANCHOR_TAU))
            v = self._topP - self._anchor
            dist = float(np.hypot(*v))
            length_t = min(max(dist, cfg.ORB_VORTEX_LEN_MIN), cfg.ORB_VORTEX_LEN_MAX)
            dir_t = v / dist if dist > 1.0 else np.array([0.0, -1.0], np.float32)
            b_t = float(self._smooth((dist - cfg.ORB_VORTEX_BRIDGE_START)
                                     / (cfg.ORB_VORTEX_BRIDGE_FULL - cfg.ORB_VORTEX_BRIDGE_START)))
        else:
            length_t, dir_t = cfg.ORB_VORTEX_HEIGHT, np.array([0.0, -1.0], np.float32)
            b_t = 0.0
            # ikinci el çıkınca tepe noktası mevcut uçtan dikey konuma yumuşakça iner (sıçrama yok)
            self._topP[:] = self._anchor + self._dirv * self._len
        self._bridge += (b_t - self._bridge) * (1.0 - math.exp(-dt / cfg.ORB_VORTEX_BRIDGE_TAU))
        self._two += ((1.0 if top is not None else 0.0) - self._two) * (1.0 - math.exp(-dt / 0.10))
        ka = 1.0 - math.exp(-dt / (0.04 if top is not None else 0.08))
        self._len += (length_t - self._len) * ka
        self._dirv += (dir_t - self._dirv) * ka
        self._dirv /= float(np.hypot(*self._dirv)) + 1e-6
        # Tek el S-eğrisi: üst katmanlar tabana yay gecikmesiyle gelir
        self._lagB += (self._anchor - self._lagB) * (1.0 - math.exp(-dt / cfg.ORB_VORTEX_LAG_TAU))
        self._bend = (self._lagB - self._anchor) * cfg.ORB_VORTEX_BEND
        # Müzik: yeni bas vuruşu (beat_id değişimi, kare başına en çok bir kez) ->
        # tabandan tepeye parlama dalgası + anlık dönüş artışı
        if new_beat:
            self._t_kick = 1.0
            self._wave_t = 0.0
        self._t_kick *= math.exp(-dt / 0.15)
        if self._wave_t is not None:
            self._wave_t += dt
            if self._wave_t > cfg.ORB_VORTEX_WAVE_SECONDS + 0.2:
                self._wave_t = None
        speed = math.hypot(*hand_vel) if hand_vel is not None else 0.0
        if speed >= cfg.ORB_VORTEX_FAST_SPEED:
            self._boost = 1.0
        self._boost *= math.exp(-dt / cfg.ORB_VORTEX_BOOST_TAU)
        self._t_bass += (bass - self._t_bass) * (1.0 - math.exp(-dt / 0.08))
        pulse = 1.0 + cfg.ORB_VORTEX_BASS_RADIUS * self._t_bass + cfg.ORB_VORTEX_BEAT_KICK * self._t_kick
        self._pulse = pulse
        spin_k = 1.0 + cfg.ORB_VORTEX_SPIN_BOOST * self._boost + 0.6 * self._t_kick + 0.4 * self._t_bass
        h_old = self._t_h
        h = h_old + cfg.ORB_VORTEX_RISE * self._t_rise * dt
        wrapped = h >= 1.0
        h = h % 1.0
        bk = self._bridge
        prof = (1.0 - bk) * (1.0 - cfg.ORB_VORTEX_SPIN_DECAY * h) + bk * (1.0 - cfg.ORB_VORTEX_SPIN_DECAY * np.sin(np.pi * h))
        omega = cfg.ORB_VORTEX_SPIN * prof * self._t_w * spin_k
        self._rib_phase = (self._rib_phase + cfg.ORB_VORTEX_SPIN * 0.8 * spin_k * dt) % TAU
        th = self._t_th + omega * dt
        self._t_h, self._t_th = h.astype(np.float32), (th % TAU).astype(np.float32)
        r = self._vortex_radius(h) * self._t_rj * pulse
        z = np.sin(self._t_th)
        T = self._axis_points(h, r * np.cos(self._t_th), cfg.ORB_VORTEX_TILT_Y * r * z)
        self._tb = min(self._tb + dt / cfg.ORB_VORTEX_PULL_SECONDS, 1.0)
        e = float(self._smooth(self._tb))
        newp = self._t_start * (1.0 - e) + T * e
        w, hgt = frame_size
        newp[:, 0] = np.clip(newp[:, 0], 0, w)
        newp[:, 1] = np.clip(newp[:, 1], 0, hgt)
        vel = (newp - self._t_prev) / max(dt, 1e-3)
        vel = np.where(wrapped[:, None], self._t_vel, vel)  # h sarması ışınlanmadır: hız hesabına katılmaz
        self._t_vel = 0.6 * self._t_vel + 0.4 * vel
        self._t_prev = newp
        self._set_all_pos(newp)
        n, m = self.n, len(self.d_pos)
        self.vel[:], self.d_vel[:], self.f_vel[:] = self._t_vel[:n], self._t_vel[n:n + m], self._t_vel[n + m:]
        self.angle += self.spin * 2.0 * dt
        self.f_angle += self.f_spin * dt
        # Sahte 3B derinlik: z > 0 ön yüz büyük/parlak, z < 0 arka yüz küçük/soluk; h uçlarında yumuşak sönme
        (fs, fb), (bs, bb) = cfg.ORB_VORTEX_FRONT, cfg.ORB_VORTEX_BACK
        edge = self._smooth(h / 0.08) * self._smooth((1.0 - h) / 0.12)
        scale = ((fs + bs) * 0.5 + (fs - bs) * 0.5 * z) * (0.6 + 0.4 * edge)
        bright = ((fb + bb) * 0.5 + (fb - bb) * 0.5 * z) * (0.35 + 0.65 * edge)
        if self._wave_t is not None:  # tabandan tepeye yükselen parlama dalgası
            front = self._wave_t / cfg.ORB_VORTEX_WAVE_SECONDS
            bright = bright * (1.0 + cfg.ORB_VORTEX_WAVE_GAIN * np.exp(-((h - front) / 0.11) ** 2))
        self._z = z.astype(np.float32)
        self._vfront = z >= -0.05
        self._vscale = (1.0 + (scale - 1.0) * e).astype(np.float32)
        self._vbright = (1.0 + (bright - 1.0) * e).astype(np.float32)

    def _vortex_radius(self, h):
        """Hortum yarıçap profili: genişleyen koni ile genişleyip daralan köprünün `bridge` ile karışımı."""
        cfg = config
        h = np.asarray(h, np.float32)
        r_cone = cfg.ORB_VORTEX_R_BOT + (cfg.ORB_VORTEX_R_TOP - cfg.ORB_VORTEX_R_BOT) * (h ** cfg.ORB_VORTEX_EXPONENT)
        if self._bridge < 1e-3:
            return r_cone
        r_bridge = cfg.ORB_VORTEX_R_BOT + (cfg.ORB_VORTEX_BRIDGE_R_MID - cfg.ORB_VORTEX_R_BOT) * (np.sin(np.pi * h) ** 0.85)
        return (1.0 - self._bridge) * r_cone + self._bridge * r_bridge

    def _end_point(self):
        """Hortumun tepe noktası (iki elde bükülme sıfır: tam hedef avuçta)."""
        return self._anchor + self._dirv * self._len + self._bend * (1.0 - self._two)

    def _axis_points(self, h, off, dy, with_bend=True):
        """Eksen üzerindeki h noktasından yan (off) ve derinlik (dy) kaymasıyla ekran konumları.
        Derinlik kayması eksen boyunca uygulanır (d=[0,-1] iken eski davranışla aynı)."""
        d = self._dirv
        perp = np.array([-d[1], d[0]], np.float32)
        c = self._anchor[None, :] + d[None, :] * (self._len * h)[:, None]
        if with_bend:
            env = (1.0 - self._two) * h ** 1.5 + self._two * 0.35 * np.sin(np.pi * h)
            c = c + self._bend[None, :] * env[:, None]
        p = c + perp[None, :] * off[:, None]
        p += (-d)[None, :] * np.asarray(dy, np.float32)[:, None]
        return p.astype(np.float32)

    # ---- Fizik ----

    def _update_extras(self, dt, anchor, frame_size, gather):
        """Bokeh tozu ve ön plan parçaları: sürünün hareketini gecikmeyle izler."""
        w, h = frame_size
        s = config.UI_SCALE
        mean_v = self.vel.mean(axis=0)
        anchor = np.asarray(anchor, np.float32)
        if gather:
            self.d_pos += (anchor - self.d_pos) * (1.0 - math.exp(-dt / 0.10))
            self.f_pos += (anchor - self.f_pos) * (1.0 - math.exp(-dt / 0.12))
            self.f_angle += self.f_spin * dt
            return
        self._dlaunch = max(self._dlaunch - dt, 0.0)
        wob = 0.65 + 0.35 * np.sin(self._time * 0.9 + self.d_phase)
        target = anchor + self.d_off * wob[:, None]
        k = 7.0 * (0.12 if self._dlaunch > 0.0 else 1.0)
        acc = (target - self.d_pos) * k + mean_v * (0.9 * self.d_depth)[:, None]
        acc += self._rng.normal(0.0, 70.0 * s, self.d_pos.shape).astype(np.float32)
        self.d_vel += acc * dt
        self.d_vel *= math.exp(-2.2 * dt)
        self.d_pos += self.d_vel * dt
        np.clip(self.d_pos[:, 0], 0, w, out=self.d_pos[:, 0])
        np.clip(self.d_pos[:, 1], 0, h, out=self.d_pos[:, 1])
        # Ön plan: kameraya yakın, daha hızlı süzülür (paralaks)
        self.f_vel += (mean_v * 1.5 + self.f_drift - self.f_vel) * (1.0 - math.exp(-1.6 * dt))
        self.f_pos += self.f_vel * dt
        self.f_angle += self.f_spin * dt
        # Paralaks zarfı: ön plan parçaları sürü merkezinden CRYSTAL_FG_TETHER'den fazla
        # uzaklaşırsa yumuşak yayla geri çekilir; çizim ROI'si kompakt kalır.
        tether = config.CRYSTAL_FG_TETHER * s
        off = self.f_pos - anchor
        dist = np.sqrt((off ** 2).sum(1)) + 1e-3
        out = dist > tether
        if out.any():
            unit = off[out] / dist[out][:, None]
            excess = (dist[out] - tether)[:, None]
            self.f_vel[out] -= unit * excess * (12.0 * dt)
            radial = (self.f_vel[out] * unit).sum(1, keepdims=True)
            self.f_vel[out] -= unit * np.maximum(radial, 0.0) * (1.0 - math.exp(-6.0 * dt))
            self.f_drift[out] -= unit * np.maximum((self.f_drift[out] * unit).sum(1, keepdims=True), 0.0)
            hard = tether * 1.25  # sert sınır: ROI hiçbir koşulda zarfın çok dışına taşmaz
            self.f_pos[out] = anchor + unit * np.minimum(dist[out], hard)[:, None]
        for axis, limit in ((0, w), (1, h)):
            low, high = self.f_pos[:, axis] < 0, self.f_pos[:, axis] > limit
            self.f_vel[low, axis] = np.abs(self.f_vel[low, axis])
            self.f_vel[high, axis] = -np.abs(self.f_vel[high, axis])
            self.f_drift[low, axis] = np.abs(self.f_drift[low, axis])
            self.f_drift[high, axis] = -np.abs(self.f_drift[high, axis])
            np.clip(self.f_pos[:, axis], 0, limit, out=self.f_pos[:, axis])

    def update(self, dt, target, hand_vel, frame_size, bass=0.0, new_beat=False, gather_point=None, top_point=None):
        """target: elin yönlendirme noktası (None: el yok). hand_vel: (vx, vy) px/sn.

        new_beat: bu adımda yeni bir bas vuruşu var mı (LightOrbSystem beat_id değişiminden
        üretir; aynı vuruş için yalnızca bir kez True gelir).
        """
        if not self.active:
            return
        dt = min(max(dt, 0.0), 0.1)
        self._time += dt
        self._pal += (self._theme_target() - self._pal) * (1.0 - math.exp(-config.CRYSTAL_THEME_EMA * dt))
        if self.tornado and not self.gathering:
            self._update_tornado(dt, target, frame_size, bass, new_beat, hand_vel, top_point)
            return
        relax = 1.0 - math.exp(-dt / 0.1)
        self._vfront[:] = True
        self._z[:] = 0.0
        self._vscale += (1.0 - self._vscale) * relax  # hortumdan çıkınca derinlik ölçeği yumuşakça sönümlenir
        self._vbright += (1.0 - self._vbright) * relax
        if self.gathering:
            if gather_point is not None:
                self._gather_to = (float(gather_point[0]), float(gather_point[1]))
            self._gather_t += dt
            goal = np.asarray(self._gather_to, np.float32)
            tau = 0.09
            step = 1.0 - math.exp(-dt / tau)
            delta = goal - self.pos
            self.vel[:] = delta / tau * 0.5
            self.pos += delta * step
            self.angle += self.spin * dt
            self._update_extras(dt, goal, frame_size, True)
            if self._gather_t >= config.ORB_CRYSTAL_GATHER_SECONDS:
                self.gather_done = True
            return

        s = config.UI_SCALE
        speed = math.hypot(*hand_vel) if hand_vel is not None else 0.0
        acc = np.zeros_like(self.pos)
        if target is not None:
            self.orbit_phase += self.orbit_w * dt
            wobble = 1.0 + 0.18 * np.sin(self._time * 3.1 + self.orbit_r)
            ring = np.stack([np.cos(self.orbit_phase), np.sin(self.orbit_phase)], 1)
            desired = np.asarray(target, np.float32) + ring * (self.orbit_r * wobble)[:, None]
            follow = config.ORB_CRYSTAL_FOLLOW * (0.12 if self._launch > 0.0 else 1.0)
            acc += (desired - self.pos) * follow
            acc += np.asarray(hand_vel, np.float32) * config.ORB_CRYSTAL_PUSH
            if speed >= config.ORB_CRYSTAL_SWIPE_SPEED and self._cool <= 0.0:
                kick = self._rng.uniform(0.75, 1.15, self.n).astype(np.float32)
                self.vel += np.asarray(hand_vel, np.float32) * kick[:, None] * 0.9
                self._launch, self._cool = 0.5, 0.35
            damping = 1.3 if self._launch > 0.0 else 6.5
        else:
            sway = np.stack([np.sin(self._time * 0.9 + self.orbit_phase),
                             np.cos(self._time * 0.7 + self.orbit_r)], 1) * 14.0 * s
            acc += sway  # havada asılı hafif salınım
            damping = 1.6  # düşük sürtünme: süzülüp yavaşça durur
        self._launch = max(self._launch - dt, 0.0)
        self._cool = max(self._cool - dt, 0.0)

        # Ayrışma: yakın kristaller birbirini iter (22x22, vektörel).
        sep = config.ORB_CRYSTAL_SEPARATION
        diff = self.pos[:, None, :] - self.pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1)) + 1e-3
        push = np.clip(1.0 - dist / sep, 0.0, None)
        np.fill_diagonal(push, 0.0)
        acc += (diff / dist[..., None] * push[..., None]).sum(1) * 900.0 * s

        center = self.pos.mean(axis=0)
        if new_beat:  # yeni bas vuruşu: hafif dışa titreşim
            out = self.pos - center
            norm = np.sqrt((out ** 2).sum(1))[:, None] + 1e-3
            self.vel += out / norm * 140.0 * s

        self.vel += acc * dt
        self.vel *= math.exp(-damping * dt)
        v = np.sqrt((self.vel ** 2).sum(1))
        over = np.maximum(v / config.ORB_CRYSTAL_MAX_SPEED, 1.0)[:, None]
        self.vel /= over
        self.pos += self.vel * dt
        # Kenarlardan elastik sekme
        w, h = frame_size
        for axis in (0, 1):
            lo, hi = self.size, (w if axis == 0 else h) - self.size
            under, above = self.pos[:, axis] < lo, self.pos[:, axis] > hi
            self.pos[under, axis] = 2 * lo[under] - self.pos[under, axis]
            self.vel[under, axis] = np.abs(self.vel[under, axis])
            self.pos[above, axis] = 2 * hi[above] - self.pos[above, axis]
            self.vel[above, axis] = -np.abs(self.vel[above, axis])
            self.pos[:, axis] = np.clip(self.pos[:, axis], lo, hi)
        self.angle += self.spin * (1.0 + np.minimum(v / 600.0, 3.0)) * dt
        self._update_extras(dt, self.pos.mean(axis=0), frame_size, False)

    def _draw_ribbons(self, small, offs, scale, gain, P, S, A):
        """Aktif temanın primary/secondary renkleriyle aşağıdan yukarı dönen sarmal şeritler ve taban halkası
        (1/4 ölçekli katmanda; mevcut tek GaussianBlur yumuşatır)."""
        cfg = config
        K, M = cfg.ORB_VORTEX_RIBBONS, (22 if scale <= 4 else 16)
        h = np.linspace(0.02, 0.98, M + 1).astype(np.float32)
        r = self._vortex_radius(h) * self._pulse
        ph = self._rib_phase + np.arange(K, dtype=np.float32)[:, None] * (TAU / K)
        th = ph + cfg.ORB_VORTEX_RIBBON_TWIST * h[None, :]            # (K, M+1)
        z = np.sin(th)
        off = (r[None, :] * np.cos(th)).reshape(-1)
        dy = (cfg.ORB_VORTEX_TILT_Y * r[None, :] * z).reshape(-1)
        pts = self._axis_points(np.tile(h, K), off, dy).reshape(K, M + 1, 2)
        p8 = np.round((pts - offs) / scale * 8.0).astype(np.int32)
        segs = np.stack([p8[:, :-1], p8[:, 1:]], 2).reshape(-1, 2, 2)
        kk = np.repeat(np.arange(K), M)
        zm = ((z[:, :-1] + z[:, 1:]) * 0.5).reshape(-1)
        boost = 1.0 + (0.8 if self._wave_t is not None else 0.0)
        for ci, col in ((0, P), (1, S)):
            for front, dim in ((False, 0.5), (True, 1.0)):
                sel = (kk % 2 == ci) & ((zm >= 0) == front)
                if sel.any():
                    cv2.polylines(small, list(segs[sel]), False,
                                  np.clip(col * gain * dim * boost * 1.1, 0, 255).tolist(), 1, cv2.LINE_AA, 3)
        # Taban: küçük dönen halka (3 yay)
        rr = cfg.ORB_VORTEX_R_BOT * cfg.ORB_VORTEX_RING_RADIUS * self._pulse / scale
        ax = (max(int(rr), 2), max(int(rr * cfg.ORB_VORTEX_TILT_Y * 2.5), 1))
        a0 = math.degrees(self._rib_phase * 1.3)
        rot = math.degrees(math.atan2(float(self._dirv[0]), -float(self._dirv[1])))  # halka eksene dik
        rings = [(self._anchor, 1.0, 1.0)]
        if self._bridge > 0.2:  # hedef avuçta sönümlenen eşleşik karşılama halkası (ters yönde döner)
            rings.append((self._end_point(), self._bridge, -1.0))
        for pt, k_ring, sgn in rings:
            c = ((pt - offs) / scale).astype(np.int32)
            for j, col in enumerate((P, S, A)):
                aa = sgn * a0 + 120 * j
                cv2.ellipse(small, (int(c[0]), int(c[1])), ax, rot, aa, aa + 80,
                            np.clip(col * gain * 1.2 * k_ring, 0, 255).tolist(), 1, cv2.LINE_AA)

    # ---- Çizim ----

    def _draw_dust_cores(self, layer, offs, dust_cols, d_sc, d_br):
        """Kameraya en yakın birkaç toza net katmanda küçük parlak çekirdek ekler.

        Sürü merkezine yakın çekirdekler söner: tozlar merkezde toplandığında (toplanma, patlama
        başı) çekirdekler üst üste binip beyaz bir leke oluşturmaz.
        """
        near = self._d_near
        if len(near) == 0:
            return
        s = config.UI_SCALE
        pos = self.d_pos[near]
        center = self.pos.mean(axis=0)
        dist = np.sqrt(((pos - center) ** 2).sum(1))
        fade = self._smooth((dist - 18.0 * s) / (70.0 * s)) * self.d_depth[near] * d_br[near]
        cols = np.clip(dust_cols[self.d_col[near]] * (config.CRYSTAL_DUST_CORE_GAIN * fade)[:, None], 0, 255)
        p8 = np.round((pos - offs) * 8.0).astype(np.int32).tolist()
        rad = np.maximum(np.round(self.d_size[near] * d_sc[near] * 0.55 * 8.0), 8).astype(np.int32).tolist()
        cols = cols.tolist()
        for i in range(len(near)):
            if fade[i] > 0.03:
                cv2.circle(layer, tuple(p8[i]), rad[i], cols[i], -1, cv2.LINE_AA, 3)

    def draw(self, frame, color=None, k=1.0, audio=None):
        """Üç katmanlı holografik cam çizimi. `color` yalnızca eski imza uyumu içindir (palet temadan gelir)."""
        if not self.active or k < 0.02:
            return
        bass = audio.bass if (audio is not None and audio.available) else 0.0
        beat = 0.45 if (audio is not None and audio.available and audio.beat) else 0.0
        live = audio is not None and audio.available
        mid = audio.mid if live else 0.0
        treb = audio.treble if live else 0.0
        lively = 1.5 if self.lively else 1.0
        hue = config.AUDIO_CRYSTAL_SHIFT * mid * lively  # mid: fasetler arası renk kayması
        gain = min(k * (1.0 + 0.8 * bass + beat), 1.6)
        spec_gain = min(k * (1.0 + 1.1 * bass + 1.2 * beat + config.AUDIO_CRYSTAL_GLINT * treb * lively), 2.0)
        chroma = config.CRYSTAL_CHROMA_PX * config.UI_SCALE * (1.0 + 1.2 * bass + beat)
        radius_k = 1.0 + 0.5 * bass + beat * 0.4
        height, width = frame.shape[:2]
        pal = self._pal
        P, S, A, SP = pal[0], pal[1], pal[2], pal[3]
        nn, mm = self.n, len(self.d_pos)
        c_sc, d_sc, f_sc = self._vscale[:nn], self._vscale[nn:nn + mm], self._vscale[nn + mm:]
        c_br, d_br, f_br = self._vbright[:nn], self._vbright[nn:nn + mm], self._vbright[nn + mm:]

        # --- ROI: sürü + toz + ön plan ---
        glow_r = float(self.size.max()) * config.ORB_CRYSTAL_GLOW * radius_k
        margin = glow_r * 1.6 + 8
        if self.tornado:  # sarmal şeritler çeperde: yarıçap kadar ek pay
            margin = max(margin, max(config.ORB_VORTEX_R_TOP, config.ORB_VORTEX_BRIDGE_R_MID * self._bridge) * self._pulse + 10)
        fm = float(self.f_size.max()) * 1.4 + 8
        allp = np.concatenate([self.pos, self.d_pos, self.f_pos] + ([self._anchor[None, :], self._end_point()[None, :]] if self.tornado else []), 0)
        mn, mx = allp.min(axis=0), allp.max(axis=0)
        x1 = max(int(min(mn[0] - margin, self.pos[:, 0].min() - margin, self.f_pos[:, 0].min() - fm)), 0)
        y1 = max(int(min(mn[1] - margin, self.pos[:, 1].min() - margin, self.f_pos[:, 1].min() - fm)), 0)
        x2 = min(int(max(mx[0] + margin, self.f_pos[:, 0].max() + fm)) + 1, width)
        y2 = min(int(max(mx[1] + margin, self.f_pos[:, 1].max() + fm)) + 1, height)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return
        ox, oy = float(x1), float(y1)
        roi = frame[y1:y2, x1:x2]

        # --- Katman 1 (1/4 ölçek): parlama + arka plan bokeh tozu + ön plan bulanık kristaller ---
        # Uzun köprüde ROI büyür: katman 1/6'ya iner. Histerezis eşikte gidip gelmeyi (titremeyi) önler.
        self._coarse = self.tornado and self._bridge > (0.3 if self._coarse else 0.6)
        scale = 6 if self._coarse else 4
        sw, sh = (x2 - x1) // scale + 1, (y2 - y1) // scale + 1
        small = np.zeros((sh, sw, 3), np.uint8)
        offs = np.array([ox, oy], np.float32)
        glow_tones = np.stack([0.55 * P + 0.45 * 255.0, S, 0.7 * A + 0.3 * 255.0], 0) * (gain * 0.26)
        gt = (glow_tones[self.tint] * c_br[:, None]).tolist()
        q = ((self.pos - offs) / scale).astype(np.int32).tolist()
        rads = np.maximum(2, (self.size * c_sc * config.ORB_CRYSTAL_GLOW * radius_k / scale)).astype(np.int32).tolist()
        for i in range(self.n):
            cv2.circle(small, tuple(q[i]), rads[i], gt[i], -1)
        dust_cols = np.stack([P, S, A, SP], 0) * (gain * 1.3)
        dq = ((self.d_pos - offs) / scale).astype(np.int32).tolist()
        # 1/4 ölçekte yarıçap: eski /2.4 bölücüsü çoğu tozu 1 px'e indirip blur'da kaybediyordu
        d_rad = self.d_size * d_sc * (1.0 + 0.5 * bass) / config.CRYSTAL_DUST_DIVISOR * (4.0 / scale)
        dr = np.maximum(1, np.round(d_rad)).astype(np.int32)
        # Küçük noktalar blur'da enerjisini yayıp silikleşir: yarıçapı küçük olan daha parlak çizilir
        # (blur maliyeti aynı kalır). Kazanç sınırlı tutulur, üst üste binen tozlar beyaza patlamasın.
        boost = np.clip(config.CRYSTAL_DUST_BOOST / (dr + 0.6), 1.0, config.CRYSTAL_DUST_BOOST)
        dust_rgb = dust_cols[self.d_col] * (d_br * boost)[:, None]
        dc = np.clip(dust_rgb, 0, 255).tolist()
        dr = dr.tolist()
        for i in range(len(dq)):
            cv2.circle(small, tuple(dq[i]), dr[i], dc[i], -1)
        # Ön plan: dolgu + zıt yönlü iki renkli kenar (1/4 ölçekte 1 px = 4 px kayma)
        ca, sa = np.cos(self.f_angle), np.sin(self.f_angle)
        fx = self.f_shape[..., 0] * (self.f_size * f_sc)[:, None]
        fy = self.f_shape[..., 1] * (self.f_size * f_sc)[:, None]
        fwx = self.f_pos[:, 0:1] + fx * ca[:, None] - fy * sa[:, None]
        fwy = self.f_pos[:, 1:2] + fx * sa[:, None] + fy * ca[:, None]
        fpts = np.round((np.stack([fwx, fwy], -1) - offs) / scale * 8.0).astype(np.int32)
        fill_a, fill_b = (0.45 * gain * (0.6 * P + 0.4 * S)).tolist(), (0.45 * gain * (0.6 * S + 0.4 * A)).tolist()
        for i in range(len(fpts)):
            poly = fpts[i, :int(self.f_nv[i])]
            b = float(f_br[i])
            cv2.fillConvexPoly(small, poly, [v * b for v in (fill_a if i % 2 == 0 else fill_b)], cv2.LINE_AA, 3)
            cv2.polylines(small, [poly + 8], True, (P * gain * 0.9 * b).tolist(), 1, cv2.LINE_AA, 3)
            cv2.polylines(small, [poly - 8], True, (S * gain * 0.9 * b).tolist(), 1, cv2.LINE_AA, 3)
        if self.tornado and config.ORB_VORTEX_RIBBONS > 0:
            self._draw_ribbons(small, offs, scale, gain, P, S, A)
        small = cv2.GaussianBlur(small, (7, 7), 1.6)
        lw, lh = x2 - x1, y2 - y1
        buf = self._layer_buf
        if buf is None or buf.shape[0] < lh or buf.shape[1] < lw:  # yalnızca büyür: kare başına ayırma yok
            old_h, old_w = buf.shape[:2] if buf is not None else (360, 640)
            buf = self._layer_buf = np.empty((max(lh, old_h), max(lw, old_w), 3), np.uint8)
        layer = cv2.resize(small, (lw, lh), dst=buf[:lh, :lw], interpolation=cv2.INTER_LINEAR)
        self._draw_dust_cores(layer, offs, dust_cols, d_sc, d_br)

        # --- Katman 2 (tam çözünürlük): net kırık cam parçaları ---
        ca, sa = np.cos(self.angle), np.sin(self.angle)
        sx = self.shape[..., 0] * (self.size * c_sc)[:, None]
        sy = self.shape[..., 1] * (self.size * c_sc)[:, None]
        wx = self.pos[:, 0:1] + sx * ca[:, None] - sy * sa[:, None] - ox
        wy = self.pos[:, 1:2] + sx * sa[:, None] + sy * ca[:, None] - oy
        world = np.stack([wx, wy], -1)                      # (n, 6, 2)
        w8 = np.round(world * 8.0).astype(np.int32)        # 3 bit kesirli (alt piksel) koordinat
        # Faset renkleri: dönüş açısına göre primary <-> secondary <-> accent karışımı ve parlaklık
        ang = self.angle[self._fac_owner]
        ph = self._fac_phase
        t = (0.5 + 0.5 * np.cos(ang + ph[:, 0] + hue))[:, None]
        u = (0.5 + 0.5 * np.sin(ang * 1.7 + ph[:, 1] + hue))[:, None]
        bright = (0.35 + 0.6 * (0.5 + 0.5 * np.cos(ang * 2.0 + ph[:, 2])))[:, None]
        fcol = ((P * (1 - t) + S * t) * (1 - 0.5 * u) + A * (0.5 * u)) * (bright * gain * config.CRYSTAL_FACET_GAIN * c_br[self._fac_owner][:, None])
        fcol = np.clip(fcol, 0, 255).tolist()
        for f in np.argsort(self._z[:nn][self._fac_owner], kind="stable").tolist():  # arka yüz önce, ön yüz üstte
            i = self._fac_owner[f]
            cv2.fillConvexPoly(layer, w8[i][self._fac_idx[f]], fcol[f], cv2.LINE_AA, 3)
        # Kromatik kenar: zıt yönlere kaydırılmış primary / secondary konturlar
        cp = chroma * 8.0
        dirs = np.stack([np.cos(self.angle * 0.5 + self._chroma_phase),
                         np.sin(self.angle * 0.5 + self._chroma_phase)], 1)
        off8 = np.round(dirs * cp).astype(np.int32)
        nv = self.nv
        front = self._vfront[:nn]
        for grp, dim in ((~front, 0.62), (front, 1.0)):  # arka yüzdekiler soluk, ön yüzdekiler tam parlak
            ids = np.nonzero(grp)[0].tolist()
            if not ids:
                continue
            prim = [w8[i, :nv[i]] + off8[i] for i in ids]
            sec = [w8[i, :nv[i]] - off8[i] for i in ids]
            cv2.polylines(layer, sec, True, np.clip(S * gain * dim, 0, 255).tolist(), 1, cv2.LINE_AA, 3)
            cv2.polylines(layer, prim, True, np.clip(P * gain * dim, 0, 255).tolist(), 1, cv2.LINE_AA, 3)
        # Işığa bakan kenarlar: parlak beyaz specular çizgi
        nxt = np.roll(world, -1, axis=1)
        d = nxt - world
        ln = np.sqrt((d ** 2).sum(-1)) + 1e-6
        nrm = np.stack([d[..., 1], -d[..., 0]], -1) / ln[..., None]
        mid_pt = (world + nxt) * 0.5 - (self.pos - offs)[:, None, :]
        nrm = np.where(((mid_pt * nrm).sum(-1) < 0)[..., None], -nrm, nrm)
        facing = ((nrm @ _LIGHT_DIR) > 0.5) & (ln > 2.0)
        w8n = np.roll(w8, -1, axis=1)
        for grp, dim in ((~front, 0.62), (front, 1.0)):
            a_idx, b_idx = np.nonzero(facing & grp[:, None])
            if len(a_idx):
                segs = np.stack([w8[a_idx, b_idx], w8n[a_idx, b_idx]], 1)
                cv2.polylines(layer, list(segs), False, np.clip(SP * spec_gain * dim, 0, 255).tolist(), 1, cv2.LINE_AA, 3)
        spec_c = np.clip(SP * spec_gain, 0, 255).tolist()
        # Açıya bağlı mikro iç parıltı (glint): bas vuruşunda daha sık
        thr = 0.9 - 0.2 * min(bass + beat + treb * lively, 1.0)
        glint = np.cos(self.angle * 3.0 + self._glint_phase)
        for i in np.nonzero(glint > thr)[0]:
            gx, gy = w8[i, self._glint_vertex[i]]
            arm = int((3.0 + 5.0 * (glint[i] - thr) / (1.0 - thr + 1e-6) * spec_gain) * 8)
            cv2.line(layer, (gx - arm, gy), (gx + arm, gy), spec_c, 1, cv2.LINE_AA, 3)
            cv2.line(layer, (gx, gy - arm), (gx, gy + arm), spec_c, 1, cv2.LINE_AA, 3)
        cv2.add(roi, layer, dst=roi)
