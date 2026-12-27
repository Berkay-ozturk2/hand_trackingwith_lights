"""Kristal kelebek sürüsü (ORB_PASS): fasetli prizma kanatlar ve kadrajda kalıcı dolaşma."""

import cv2
import numpy as np

import config

from .common import TAU

# Sağ kanat çifti, birim koordinat (y aşağı); sol taraf x ekseninde aynasıdır.
_WING = np.array([
    (0.04, -0.12), (0.24, -0.68), (0.66, -1.04), (1.08, -1.00),  # üst kanat: kök, ön kenar, kıvrık uç
    (0.86, -0.56), (0.94, -0.20), (0.60, 0.02),  # hafif oyuk dış kenar
    (0.04, 0.02), (0.64, 0.08), (0.80, 0.42), (0.56, 0.72),  # alt kanat
    (0.48, 1.24), (0.20, 0.62),  # kuyruk ucu ve ortadaki V çentiğin kenarı
], np.float32)
# Köklerden dışa ışın gibi açılan 7 faset (iki kanat çiftinde 14); üçgenler son köşeyi yineler.
_FACETS = np.array([(0, 1, 2, 2), (0, 2, 3, 3), (0, 3, 4, 4), (0, 4, 5, 6),
                    (7, 8, 9, 9), (7, 9, 10, 10), (7, 10, 11, 12)])
_UPPER, _LOWER = slice(0, 7), slice(7, 13)  # köşelerin üst ve alt kanat dilimleri
_CONTOUR = np.array(((0, 1, 2, 3, 4, 5, 6), (7, 8, 9, 10, 11, 12, 12)))  # üst+alt tek 7-köşeli dizi
_RIBS = np.array(((0, 2), (0, 3), (0, 4), (7, 9), (7, 10)))  # fasetlerin birleştiği çizgiler
_LIT = slice(1, 4)  # sol üstten gelen ışığı alan ön kenar
_GLINTS = np.array((3, 2, 11, 5))  # parıldayabilen köşeler
_BODY = [(0.0, -0.30), (0.0, 0.42)]
_FEELERS = [(0.0, -0.30), (0.10, -0.58), (0.24, -0.74), (0.0, -0.30), (-0.10, -0.58), (-0.24, -0.74)]
_LOBES = [(0.55, -0.53), (-0.55, -0.53), (0.0, 0.53)]  # hale merkezleri: sağ ve sol üst kanat, alt kanatlar
# Bir kelebeğin bütün noktaları: sağ kanat (13), sol kanat (13), gövde (2), duyargalar (2 x 3), hale (3)
_POINTS = np.concatenate([_WING, _WING * (-1.0, 1.0), _BODY, _FEELERS, _LOBES]).astype(np.float32)
_POINTS_X = _POINTS[:, 0]
_POINTS_Y = _POINTS[:, 1]
_POINTS_LIFT = 0.22 * np.abs(_POINTS_X)
_GLASS_SHADE = (75, 75, 75)  # camın altındaki zeminden çıkarılan parlaklık
_THIRDS = np.arange(3, dtype=np.float32) * (TAU / 3.0)
_SIDE_PHASE = np.array((0.0, 0.9), np.float32)[None, :, None]
_GLINT_X = np.array(((-1, 0), (1, 0)), np.int32)
_GLINT_Y = np.array(((0, -1), (0, 1)), np.int32)
_SCALE = 8  # hale katmanının küçültme oranı (1/8: yumuşak hale, 4x az blur işi)
_COLUMNS = 4  # tuvalde yan yana hücre sayısı
_FACET_BASE_GAIN = 0.72  # 4 bağımsız sabit renk kovası (P, S, A + SP parıltı) için faset parlaklığı


class CrystalButterflyFlock:
    """En fazla ORB_BUTTERFLY_MAX_COUNT prizma kelebek; doğduktan sonra kendiliğinden kaybolmazlar.

    İki katman: 1/4 ölçekte tek GaussianBlur'lu hale ve tam çözünürlükte (1/8 alt piksel) fasetler,
    kromatik kontur, gümüş damar ve köşe parıltıları. Hepsi, kelebek başına bir hücresi olan küçük ve
    bitişik bir tuvale çizilir (tam kare katmandan çok daha hızlı), sonra her hücre kendi yerinde kareye
    eklenir. Camın altındaki zemin biraz koyulaşır ki parlak duvarda da renkler seçilsin.
    """

    def __init__(self, seed=17):
        rng = self._rng = np.random.default_rng(seed)
        n = config.ORB_BUTTERFLY_MAX_COUNT
        self.count = 0
        self._carry = 0.0
        self._time = 0.0
        self.pos = np.zeros((n, 2), np.float32)
        self.vel = np.zeros((n, 2), np.float32)
        self.age = np.zeros(n, np.float32)
        self.size = rng.uniform(*config.ORB_BUTTERFLY_SIZE, n).astype(np.float32)
        self._cruise = rng.uniform(*config.ORB_BUTTERFLY_CRUISE, n).astype(np.float32)
        self._flap = rng.uniform(0, TAU, n).astype(np.float32)
        self._flap_speed = rng.uniform(*config.ORB_BUTTERFLY_FLAP_SPEED, n).astype(np.float32)
        self._tilt = np.zeros(n, np.float32)
        # Yön sapması: iki farklı frekanslı sinüsün toplamı
        self._wander_hz = np.stack([rng.uniform(0.10, 0.22, n), rng.uniform(0.30, 0.55, n)], 1).astype(np.float32)
        self._wander_phase = rng.uniform(0, TAU, (n, 2)).astype(np.float32)
        self._facet_phase = rng.uniform(0, TAU, (n, len(_FACETS), 2)).astype(np.float32)
        self._glint_phase = rng.uniform(0, TAU, (n, 2, len(_GLINTS))).astype(np.float32)
        self._chroma = rng.uniform(0, TAU, n).astype(np.float32)
        self._chroma_unit = np.stack([np.cos(self._chroma), np.sin(self._chroma)], 1).astype(np.float32)
        self._grid = np.stack([np.arange(n) % _COLUMNS, np.arange(n) // _COLUMNS], 1)
        self._buffers = np.empty((2, 0), np.uint8)  # 3 kanallı katman ve SIMD cam gölgesi
        self._small_buf = None  # 1/4 ölçekli hale tamponu
        self._small_blur_buf = None  # bulanıklaştırılmış hale tamponu

    @property
    def centroid(self):
        return tuple(float(v) for v in self.pos[:self.count].mean(axis=0))

    @property
    def spread(self):
        """Kelebeklerin sürü merkezine ortalama uzaklığı, piksel."""
        pos = self.pos[:self.count]
        return float(np.hypot(*(pos - pos.mean(axis=0)).T).mean())

    def clear(self):
        self.count, self._carry = 0, 0.0

    # ---- Fizik ----

    def begin(self, source, frame_size):
        """Sürüyü ilk kelebekle başlatır; gerisi update() ile doğar."""
        self.clear()
        self._spawn(source, frame_size)

    def _spawn(self, source, frame_size):
        origin, tips = source
        rng, i = self._rng, self.count
        at = tips[rng.integers(len(tips))] if len(tips) and i and rng.random() < 0.5 else origin
        heading = rng.uniform(-0.9, 0.9) * np.pi - np.pi / 2  # çoğunlukla yukarı doğru dağılır
        self.pos[i] = np.clip(at, self.size[i], np.array(frame_size) - self.size[i])
        self.vel[i] = np.array((np.cos(heading), np.sin(heading))) * config.ORB_BUTTERFLY_MAX_SPEED
        self.age[i] = self._tilt[i] = 0.0
        self.count += 1

    def update(self, dt, source, frame_size):
        """source: (iki başparmağın ortası, parmak uçları); poz sürmüyorsa None (yeni kelebek doğmaz)."""
        self._time += dt
        if source is None:
            self._carry = 0.0
        else:
            self._carry += config.ORB_BUTTERFLY_RATE * dt
            while self._carry >= 1.0:
                self._carry -= 1.0
                if self.count < config.ORB_BUTTERFLY_MAX_COUNT:
                    self._spawn(source, frame_size)
        n = self.count
        if n == 0:
            return
        pos, vel, size = self.pos[:n], self.vel[:n], self.size[:n]
        self.age[:n] += dt
        self._flap[:n] = (self._flap[:n] + self._flap_speed[:n] * dt) % TAU

        # Kenar payında içeri dönüş: hız yönü içe doğru kavislenir, sert sekme yoktur.
        margin = config.ORB_BUTTERFLY_MARGIN
        bounds = np.array(frame_size, np.float32)
        near = np.clip((margin - pos) / margin, 0.0, 1.0) - np.clip((pos - bounds + margin) / margin, 0.0, 1.0)
        depth = np.minimum(np.hypot(near[:, 0], near[:, 1]), 1.0)
        away = vel[:, 0] * near[:, 1] - vel[:, 1] * near[:, 0]  # içe dönmek için dönüş yönü
        wander = 1.1 * np.sin(TAU * self._wander_hz[:n] * self._time + self._wander_phase[:n]).sum(axis=1)
        facing_in = (vel * near).sum(axis=1) / (np.hypot(*vel.T) * np.maximum(depth, 1e-3) + 1e-3) > 0.8
        turn = wander * (1.0 - depth) + np.where(facing_in, 0.0, np.where(away >= 0.0, 1.0, -1.0)
                                                 * config.ORB_BUTTERFLY_TURN * depth)
        cos, sin = np.cos(turn * dt), np.sin(turn * dt)
        vel[:] = np.stack([vel[:, 0] * cos - vel[:, 1] * sin, vel[:, 0] * sin + vel[:, 1] * cos], 1)
        speed = np.hypot(vel[:, 0], vel[:, 1]) + 1e-3
        settle = 1.0 - np.exp(-dt / 0.7)  # doğuş hızı kısa sürede süzülme hızına iner
        vel *= (1.0 + (self._cruise[:n] / speed - 1.0) * settle)[:, None]

        # Ayrışma: yakın kelebekler birbirini hafifçe iter; kenar itkisi dönüşü destekler.
        apart = pos[:, None] - pos[None]
        gap = np.sqrt((apart ** 2).sum(-1)) + 1e-3
        push = np.clip(1.0 - gap / config.ORB_BUTTERFLY_SEPARATION, 0.0, None)
        np.fill_diagonal(push, 0.0)
        force = (apart / gap[..., None] * push[..., None]).sum(axis=1) + 1.5 * near * np.abs(near)
        vel += force * config.ORB_BUTTERFLY_PUSH * dt
        speed = np.hypot(vel[:, 0], vel[:, 1]) + 1e-3
        limited = np.clip(speed, config.ORB_BUTTERFLY_MIN_SPEED, config.ORB_BUTTERFLY_MAX_SPEED)
        vel *= (limited / speed)[:, None]
        pos += vel * dt
        np.clip(pos, size[:, None], bounds - size[:, None], out=pos)  # güvenlik sınırı
        lean = np.clip(vel[:, 0] / config.ORB_BUTTERFLY_CRUISE[1], -1.0, 1.0) * config.ORB_BUTTERFLY_TILT
        self._tilt[:n] += (lean - self._tilt[:n]) * (1.0 - np.exp(-dt / 0.25))

    # ---- Çizim ----

    def _shape(self, scale, spread):
        """Kelebeklerin merkeze göre bütün noktaları: (n, len(_POINTS), 2) piksel."""
        n = self.count
        spread, tilt = spread[:, None], self._tilt[:n, None]
        x = _POINTS_X * spread
        y = _POINTS_Y - _POINTS_LIFT * (1.0 - spread)  # kapanan kanat yukarı kalkar
        cos, sin = np.cos(tilt), np.sin(tilt)
        placed = np.stack([x * cos - y * sin, x * sin + y * cos], -1) * scale[:, None, None]
        placed[..., 1] += (0.05 * np.sin(2.0 * self._flap[:n]) * scale)[:, None]  # çırpışla hafif iniş çıkış
        return placed

    def _ensure_canvas(self, canvas_h, canvas_w):
        need = canvas_h * canvas_w * 3
        if self._buffers.shape[1] < need:
            self._buffers = np.empty((2, need), np.uint8)
        sh, sw = canvas_h // _SCALE, canvas_w // _SCALE
        if self._small_buf is None or self._small_buf.shape[0] < sh or self._small_buf.shape[1] < sw:
            bh = max(sh, self._small_buf.shape[0] if self._small_buf is not None else 160)
            bw = max(sw, self._small_buf.shape[1] if self._small_buf is not None else 160)
            self._small_buf = np.empty((bh, bw, 3), np.uint8)
            self._small_blur_buf = np.empty((bh, bw, 3), np.uint8)
        layer = self._buffers[0, :need].reshape(canvas_h, canvas_w, 3)
        shade = self._buffers[1, :need].reshape(canvas_h, canvas_w, 3)
        shade.fill(0)
        small = self._small_buf[:sh, :sw]
        small.fill(0)
        return layer, shade, small, self._small_blur_buf[:sh, :sw]

    def draw(self, frame, palette, k=1.0, audio=None, lively=False):
        """palette: CRYSTAL_THEMES sırasındaki (primary, secondary, accent, specular) BGR renkleri."""
        n = self.count
        if n == 0 or k < 0.02:
            return
        live = audio is not None and audio.available
        bass, mid, treble = (audio.bass, audio.mid, audio.treble) if live else (0.0, 0.0, 0.0)
        beat = 0.45 if live and audio.beat else 0.0
        strong = 1.5 if lively else 1.0
        hue = config.AUDIO_CRYSTAL_SHIFT * mid * strong
        gain = min(k * (1.0 + 0.8 * bass + beat), 1.6)
        spec_gain = min(k * (1.0 + 1.1 * bass + beat + config.AUDIO_CRYSTAL_GLINT * treble * strong), 2.0)
        P, S, A, SP = palette
        flap = self._flap[:n]
        fade = np.clip(self.age[:n] / config.ORB_BUTTERFLY_FADE_IN, 0.0, 1.0)
        fade = fade * fade * (3.0 - 2.0 * fade)
        scale = self.size[:n] * (0.4 + 0.6 * fade)
        spread = 0.28 + 0.72 * np.abs(np.cos(flap))
        points = self._shape(scale, spread)

        # Her kelebeğin tuvalde kendi hücresi vardır; üst üste gelenler karede ışık gibi toplanır.
        reach = np.abs(points[:, :26]).max(axis=(0, 1)) + 1.5 * _SCALE + 0.08 * float(scale.max())
        half_w, half_h = (int(np.ceil(value / _SCALE)) * _SCALE for value in reach)
        corners = self._grid[:n] * (2 * half_w, 2 * half_h)
        points += (corners + (half_w, half_h))[:, None]
        canvas_h, canvas_w = -(-n // _COLUMNS) * 2 * half_h, _COLUMNS * 2 * half_w
        layer, shade, small, small_blur = self._ensure_canvas(canvas_h, canvas_w)

        # --- Katman 1 (1/8 ölçek): kanatların ve gövdenin prizma halesi ---
        circle = cv2.circle
        halo_gain = (0.36 * gain * fade)[:, None]
        inv_scale = 1.0 / _SCALE
        for lobe, radius, tone in ((-3, 0.56, P), (-2, 0.56, S), (-1, 0.52, A)):
            centers = (points[:, lobe] * inv_scale).astype(np.int32).tolist()
            radii = np.maximum((scale * (radius * inv_scale)).astype(np.int32), 1).tolist()
            colors = np.minimum(tone * halo_gain, 255.0).tolist()
            for center, rad, col in zip(centers, radii, colors):
                circle(small, center, rad, col, -1)
        cv2.GaussianBlur(small, (3, 3), 0.9, dst=small_blur)
        cv2.resize(small_blur, (canvas_w, canvas_h), dst=layer, interpolation=cv2.INTER_LINEAR)

        # --- Katman 2 (tam çözünürlük): fasetler ---
        p8 = (points * 8.0).astype(np.int32)
        w8, body, feelers = p8[:, :26].reshape(n, 2, 13, 2), p8[:, 26:28], p8[:, 28:34].reshape(n, 2, 3, 2)
        contours = w8[:, :, _CONTOUR].reshape(n, 4, 7, 2)
        flat_contours = contours.reshape(-1, 7, 2)
        fill_poly = cv2.fillPoly
        fill_poly(shade, flat_contours, _GLASS_SHADE, cv2.LINE_8, 3)

        angle = (flap + 2.0 * self._tilt[:n])[:, None, None] + _SIDE_PHASE
        phase = self._facet_phase[:n, None]
        shine = 0.5 + 0.5 * np.cos(angle * 2.0 + phase[..., 1])
        polygons = w8[:, :, _FACETS].reshape(-1, 4, 2)
        levels = np.ceil(fade * 4.0).astype(np.int32)
        all_full = bool((levels == 4).all())
        fgain = gain * config.ORB_BUTTERFLY_FACET_GAIN
        if all_full:
            # Kanatları tek çağrıda P ile doldur, ardından yalnızca S, A ve SP fasetlerini bindir (<=4 fillPoly).
            fill_poly(layer, flat_contours, np.minimum(P * (fgain * _FACET_BASE_GAIN), 255.0).tolist(),
                      cv2.LINE_8, 3)
            dom = np.floor((angle + phase[..., 0] + hue) * (3.0 / TAU) + 0.5).astype(np.int32) % 3
            buckets = np.where(shine.reshape(-1) > 0.85, 3, dom.reshape(-1))
            for b, tone_vec in (
                (1, np.minimum(S * (fgain * _FACET_BASE_GAIN), 255.0).tolist()),
                (2, np.minimum(A * (fgain * _FACET_BASE_GAIN), 255.0).tolist()),
                (3, np.minimum(SP * fgain, 255.0).tolist()),
            ):
                sel = np.flatnonzero(buckets == b)
                if sel.size:
                    fill_poly(layer, polygons[sel], tone_vec, cv2.LINE_8, 3)
        else:
            # Doğuş sönümlemesi sürerken (<0.25 sn) her kelebeğin kendi fade değeriyle tam faset rengi.
            weights = 0.5 + 0.5 * np.cos((angle + phase[..., 0] + hue)[..., None] + _THIRDS)
            weights *= weights
            weights *= weights
            weights /= weights.sum(axis=-1, keepdims=True)
            flash = (np.clip(shine - 0.88, 0.0, None) * 4.0)[..., None]
            color = (weights @ palette[:3]) * (1.0 - flash) + SP * flash
            color *= (0.35 + 0.65 * shine)[..., None] * (fgain * fade)[:, None, None, None]
            np.minimum(color, 255.0, out=color)
            fill_convex = cv2.fillConvexPoly
            for polygon, tone in zip(polygons, color.reshape(-1, 3).tolist()):
                fill_convex(layer, polygon, tone, cv2.LINE_8, 3)

        # --- Çizgiler: aynı parlaklıktaki kelebekler birleştirilmiş çağrılarla çizilir ---
        shift = config.CRYSTAL_CHROMA_PX * config.UI_SCALE * (1.0 + 1.2 * bass + beat) * 8.0
        offset = (self._chroma_unit[:n] * shift).astype(np.int32)
        sparkle = np.cos(3.0 * flap[:, None, None] + self._glint_phase[:n])
        limit = 0.90 - 0.2 * min(bass + beat + treble * strong, 1.0)

        P_l, S_l, SP_l = P.tolist(), S.tolist(), SP.tolist()
        polylines = cv2.polylines
        body_thick = max(1, round(2 * config.UI_SCALE))

        def draw_lines(pts, tone, strength, closed=False, thickness=1):
            polylines(layer, pts, closed, [min(ch * strength, 255.0) for ch in tone],
                      thickness, cv2.LINE_8, 3)

        groups = ((None, 1.0),) if all_full else (
            (np.nonzero(levels == lvl)[0], lvl / 4.0) for lvl in np.unique(levels[levels > 0]).tolist()
        )
        for ids, dim in groups:
            if ids is None:
                wing, cont, moved, b_seg, f_seg = w8, contours, offset[:, None, None], body, feelers
                glint_mask = sparkle > limit
            else:
                wing, cont = w8[ids], contours[ids]
                moved, b_seg, f_seg = offset[ids][:, None, None], body[ids], feelers[ids]
                glint_mask = (sparkle > limit) & (levels == round(dim * 4.0))[:, None, None]
            draw_lines((cont - moved).reshape(-1, 7, 2), S_l, gain * dim, True)
            draw_lines((cont + moved).reshape(-1, 7, 2), P_l, gain * dim, True)
            draw_lines(wing[:, :, _RIBS].reshape(-1, 2, 2), SP_l, 0.55 * spec_gain * dim)
            draw_lines(f_seg.reshape(-1, 3, 2), SP_l, 0.6 * spec_gain * dim)
            draw_lines(wing[:, :, _LIT].reshape(-1, 3, 2), SP_l, spec_gain * dim)
            draw_lines(b_seg, SP_l, 0.9 * spec_gain * dim, False, body_thick)
            i, side, corner = np.nonzero(glint_mask)
            if len(i):  # ışık alan köşede dört kollu küçük yıldız
                arm = ((3.0 + 5.0 * (sparkle[i, side, corner] - limit) / (1.0 - limit) * spec_gain)
                       * config.UI_SCALE * 8.0).astype(np.int32)[:, None, None]
                center = w8[i, side, _GLINTS[corner]][:, None]
                draw_lines(np.concatenate((center + arm * _GLINT_X, center + arm * _GLINT_Y), axis=0),
                           SP_l, spec_gain * dim)

        height, width = frame.shape[:2]
        sub, add = cv2.subtract, cv2.add
        for (column, row), (x, y) in zip(corners.tolist(), np.floor(self.pos[:n]).astype(np.int32).tolist()):
            left, top = x - half_w, y - half_h
            x1, y1, x2, y2 = max(left, 0), max(top, 0), min(x + half_w, width), min(y + half_h, height)
            if x1 < x2 and y1 < y2:
                part = slice(row + y1 - top, row + y2 - top), slice(column + x1 - left, column + x2 - left)
                area = frame[y1:y2, x1:x2]
                sub(area, shade[part], dst=area)
                add(area, layer[part], dst=area)
