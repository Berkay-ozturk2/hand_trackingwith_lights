"""Sanal ışık motoru: kişi/arka plan katmanları, kenar ışığı, spot ve bağımsız bölgeler.

Bölge yoksa tek bir görünüm tüm kareye uygulanır. Bölge varsa her bölgenin kendi
görünümü (mod, renk, parlaklık) ve maskesi olur; bölge dışı orijinal kalır.
"""

import colorsys
import time

import cv2
import numpy as np

import config
from detector import ControlState

_LEVELS = np.linspace(0.0, 1.0, 256, dtype=np.float32)
_MID = 128.0 / 255.0
_LUMA = np.array((0.114, 0.587, 0.299), np.float32)  # B, G, R
_VISIBLE = 0.004  # bunun altındaki maske değeri 8 bit görüntüde fark yaratmaz
_DILATE = np.ones((3, 3), np.uint8)
_MIN_WEIGHT = np.float32(1e-3)  # bulanıklıkta kişi piksellerinin payı


def build_lut(gamma, tint):
    """uint8 girişten float32 çıkışa giden (256, 1, 3) gamma + renk tablosu.

    gamma < 1 karartır, gamma > 1 aydınlatır.
    """
    gamma = min(max(gamma, config.GAMMA_MIN), config.GAMMA_MAX)
    curve = np.power(_LEVELS, 1.0 / gamma) * 255.0
    return (curve[:, None] * np.asarray(tint, np.float32)).reshape(256, 1, 3)


def byte_lut(gamma, tint, peak=1.0):
    """build_lut tablosunun uint8 hali. peak: taşmasın diye bölünen, sonra geri çarpılan kat."""
    return cv2.convertScaleAbs(build_lut(gamma, tint), alpha=1.0 / peak).reshape(256, 1, 3)


def gamma_for_gain(gain, tint):
    """Orta griyi (tint dahil) orijinalin `gain` katına indiren gamma değeri."""
    gain = min(max(gain / float(np.dot(_LUMA, tint)), 0.05), 1.0)
    return float(np.log(_MID) / np.log(_MID * gain))


def opposite_rim(rgb):
    """Seçilen (R, G, B) rengine uyumlu karşı kenar tonu, (B, G, R)."""
    hue, saturation, value = colorsys.rgb_to_hsv(*(v / 255.0 for v in rgb))
    shifted = colorsys.hsv_to_rgb((hue + config.CUSTOM_RIM_HUE_SHIFT) % 1.0, saturation, value)
    return tuple(round(v * 255) for v in reversed(shifted))


def custom_mode(rgb):
    """Seçilen (R, G, B) renginden atmosfer modu üretir."""
    bgr = rgb[::-1]
    tint = tuple(
        config.CUSTOM_TINT_GAIN * (1.0 - config.CUSTOM_TINT_STRENGTH * (1.0 - value / 255.0))
        for value in bgr
    )
    return config.LightMode(
        "Custom RGB", config.CUSTOM_DARKEN, tint, config.CUSTOM_VIGNETTE, tuple(bgr),
        opposite_rim(rgb),
    )


def resolve_mode(control, region=None):
    """Tüm karenin (veya verilen bölgenin) etkin modu. HUD da bunu kullanır."""
    if control.lights_off:
        return config.LIGHTS_OFF
    source = control if region is None else region
    if source.custom_rgb is not None:
        return custom_mode(source.custom_rgb)
    return control.mode if region is None else region.mode


def targets(mode, brightness, lights_off):
    """Bir mod için hedef arka plan / ön plan gamma ve renk değerleri."""
    tint = np.array(mode.tint, np.float32)
    darken = mode.background_darken
    key = 1.0 + (np.array(config.KEY_LIGHT_TINT, np.float32) - 1.0) * darken
    front_tint = (1.0 + (tint - 1.0) * config.FOREGROUND_TINT_STRENGTH) * key

    t = 1.0
    if not lights_off:
        t = (brightness - config.DIMMER_MIN) / (1.0 - config.DIMMER_MIN)

    back_gamma = gamma_for_gain(1.0 - darken, tint)
    back_gamma = config.GAMMA_MIN + t * (back_gamma - config.GAMMA_MIN)

    floor = config.FOREGROUND_MIN_GAIN
    front_gain = floor + t * (1.0 - floor) * (1.0 - darken)
    front_gamma = gamma_for_gain(front_gain, front_tint)
    return back_gamma, tint, front_gamma, front_tint


def _audio_brightness(brightness, mult):
    """Kullanıcının parlaklığını ses çarpanıyla ölçekler; alt sınır DIMMER_MIN (ışık sönmez)."""
    return min(max(brightness * mult, config.DIMMER_MIN), config.AUDIO_MULT_MAX)


def _ema(current, target, alpha):
    return current + alpha * (target - current)


def _lift_target(mode, brightness, lights_off):
    """Bir görünümün düşük ışıkta gölge kaldırma payı (0..1).

    Işık etkin değilse (doğal mod, ışıklar kapalı) 0: sanal ışık yoksa görüntü
    olduğu gibi kalır. Dimmer kısıldıkça pay da azalır.
    """
    if lights_off:
        return 0.0
    active = mode.background_darken > 0.0 or any(abs(v - 1.0) > 0.01 for v in mode.tint)
    if not active:
        return 0.0
    return (brightness - config.DIMMER_MIN) / (1.0 - config.DIMMER_MIN)


def screen_lut(strength, tint):
    """uint8 (256, 1, 3) tablo: girişin `strength` kadarı, rengi tint ile (en parlak kanal 1)."""
    tint = np.asarray(tint, np.float32)
    tint = tint / max(float(tint.max()), 1.0)
    return cv2.convertScaleAbs(_LEVELS[:, None] * 255.0 * strength * tint).reshape(256, 1, 3)


class TemporalDenoiser:
    """Hareket korumalı özyinelemeli (EMA) zamansal süzgeç, uint8.

    Önceki süzülmüş kareyle fark küçükse (gürültü) önceki karenin payı artar;
    fark büyükse (hareket) pay 0'a düşer, böylece hayalet kalmaz.
    """

    _STEPS = 10

    def __init__(self):
        self._previous = None
        self._output = None
        self._ones = None
        self._luts = {}

    def reset(self):
        self._previous = None

    def _weights(self, step):
        """step'e göre piksel farkından 'önceki kare ağırlığı' tablosu (float32, 256).

        blendLinear ağırlıkları normalleştirir: yeni kareye 1, öncekine w/(1-w)
        verilirse önceki karenin gerçek payı w olur.
        """
        if step not in self._luts:
            diff = np.arange(256, dtype=np.float32)
            gate = np.clip(
                (diff - config.TEMPORAL_DIFF_LOW)
                / (config.TEMPORAL_DIFF_HIGH - config.TEMPORAL_DIFF_LOW), 0.0, 1.0,
            )
            gate = gate * gate * (3.0 - 2.0 * gate)  # smoothstep
            share = config.TEMPORAL_MAX_WEIGHT * step / self._STEPS * (1.0 - gate)
            self._luts[step] = (share / (1.0 - share)).astype(np.float32)
        return self._luts[step]

    def apply(self, frame, factor):
        """Yeni bir süzülmüş uint8 kare döndürür; frame değişmez."""
        previous = self._previous
        if previous is None or previous.shape != frame.shape:
            self._previous = frame.copy()
            self._output = np.empty_like(frame)
            self._ones = np.ones(frame.shape[:2], np.float32)
            return self._previous
        step = min(self._STEPS, max(1, round(factor * self._STEPS)))
        # Kanallar arası ortalama fark tek ağırlık haritası verir (renk saçağı olmaz).
        diff = cv2.cvtColor(cv2.absdiff(frame, previous), cv2.COLOR_BGR2GRAY)
        weight = cv2.LUT(diff, self._weights(step))
        cv2.blendLinear(frame, previous, self._ones, weight, dst=self._output)
        self._previous, self._output = self._output, self._previous
        return self._previous


def _rim_right_target(mode, split_rim):
    """Sağ kenarın hedef rengi; çift renk kapalıysa veya modda tanımsızsa soldakiyle aynı."""
    split = split_rim and mode.rim_right is not None
    return np.array(mode.rim_right if split else mode.rim, np.float32)


class _Look:
    """Bir görünümün EMA ile yumuşatılan ışık değerleri."""

    def __init__(self, mode, brightness, lights_off, split_rim=True):
        self.gamma, self.tint, self.front_gamma, self.front_tint = targets(
            mode, brightness, lights_off
        )
        self.vignette = mode.vignette
        self.rim = np.array(mode.rim, np.float32)
        self.rim_right = _rim_right_target(mode, split_rim)
        self.lift = _lift_target(mode, brightness, lights_off)
        self._gain_key = None
        self._gain = None

    def update(self, mode, brightness, lights_off, alpha, split_rim=True):
        """alpha: parlaklık geçiş hızı (dimmer sırasında daha hızlı)."""
        self.lift = _ema(self.lift, _lift_target(mode, brightness, lights_off), config.EMA_MODE)
        gamma, tint, front_gamma, front_tint = targets(mode, brightness, lights_off)
        self.gamma = _ema(self.gamma, gamma, alpha)
        self.front_gamma = _ema(self.front_gamma, front_gamma, alpha)
        self.tint = _ema(self.tint, tint, config.EMA_MODE)
        self.front_tint = _ema(self.front_tint, front_tint, config.EMA_MODE)
        self.vignette = _ema(self.vignette, mode.vignette, config.EMA_MODE)
        self.rim = _ema(self.rim, np.array(mode.rim, np.float32), config.EMA_MODE)
        self.rim_right = _ema(
            self.rim_right, _rim_right_target(mode, split_rim), config.EMA_MODE
        )

    def vignette_gain(self, falloff, rect):
        """rect alanının uint8 vinyet kazancı (255 = 1.0); değer veya alan değişmedikçe yeniden kullanılır."""
        key = (round(self.vignette * 500), rect)
        if key != self._gain_key:
            x, y, w, h = rect
            small = 1.0 - self.vignette * falloff[y:y + h, x:x + w]
            # 3 kanala küçükken çoğaltmak, büyüttükten sonra çoğaltmaktan hızlıdır.
            small = cv2.convertScaleAbs(small, alpha=255.0)
            self._gain = cv2.resize(
                cv2.merge((small, small, small)),
                (w * config.MASK_SCALE, h * config.MASK_SCALE),
                interpolation=cv2.INTER_LINEAR,
            )
            self._gain_key = key
        return self._gain


class _SpotLook:
    """Spot için sabit görünüm: nötr renk, tam gölge kaldırma payı."""

    tint = (1.0, 1.0, 1.0)
    lift = 1.0


_SPOT_LOOK = _SpotLook()


class _Layer:
    """Tek bir bölgenin görünümü ve yumuşak kenarlı 1/4 maskesi."""

    def __init__(self, target, look, visible_now):
        self.target = target
        self.look = look
        self.mask = target.copy() if visible_now else np.zeros_like(target)
        self.alive = True


class VirtualLightingEngine:
    def __init__(self):
        start = ControlState()
        self.base = _Look(config.MODES[0], start.dimmer, False)
        self.base_weight = 1.0  # tüm kare görünümünün ağırlığı; bölge varken 0'a iner
        self.layers = {}  # (id, bbox) -> _Layer, oluşturulma sırasıyla
        self.spot_intensity = 0.0
        self.spot_position = (config.FRAME_WIDTH / 2, config.FRAME_HEIGHT / 2)
        self._spot_lut = byte_lut(config.SPOT_GAMMA, config.SPOT_TINT)
        self.spot_radius = float(config.SPOT_RADIUS)
        self.low_light = 0.0
        self.blur_sigma = 0.0  # arka plan bulanıklığı, tam kare pikseli
        self._denoiser = TemporalDenoiser()
        self._size = None
        self._orb_kernel = self._bake_orb_kernel()
        self._orb_portal_kernel = self._bake_orb_kernel(config.ORB_PORTAL_LIGHT_RADIUS)
        self._clock = time.perf_counter
        self.lantern_level = 0.0  # 0..1: oda ne kadar kısıldı, demet ne kadar güçlü
        self.lantern_radius = float(config.LANTERN_RADIUS)
        self.lantern_position = (config.FRAME_WIDTH / 2, config.FRAME_HEIGHT / 2)
        self._lantern_state = "off"  # off | on | disperse | fade
        self._disperse_start = 0.0

    def apply(self, frame, control, person_mask=None, low_light=0.0, orb=None, audio=None):
        """uint8 BGR kareden aydınlatılmış yeni bir uint8 kare üretir.

        person_mask: 1/4 çözünürlükte float32 kişi maskesi (0..1); None ise tüm
        kare arka plan sayılır.
        low_light: 0 (aydınlık) .. 1 (karanlık). Arttıkça netleştirme kısılır,
        zamansal gürültü süzgeci ve gölge kaldıran screen katkısı devreye girer.
        control.split_rim: kişinin sol ve sağ kenarı modun iki ayrı rengiyle aydınlanır.
        control.bokeh: config.BACKGROUND_BLUR kademesi; kişi net kalır, arka plan bulanıklaşır.
        control.regions boş değilse efektler yalnızca bölgelerde görünür.
        orb: (x, y, (B, G, R), yoğunluk) hareketli radyal ışık kaynağı (Işık Paslaşma topu)
        veya None; çevresindeki yüzleri ve elleri gerçekten aydınlatır.
        audio: effects.AudioMod veya None; parlaklığı kullanıcının ayarı etrafında çarpar,
        isteğe bağlı rengi geçirir. Işıklar kapalıyken yok sayılır.
        """
        height, width = frame.shape[:2]
        if self._size != (width, height):
            self._build_grid(width, height)
        self.low_light = low_light
        if low_light > 0.02:
            frame = self._denoiser.apply(frame, low_light)
        else:
            self._denoiser.reset()
        self._update(control, audio)
        edge = self._prepare_person(person_mask)
        full = (0, 0, width // config.MASK_SCALE, height // config.MASK_SCALE)

        if self.base_weight >= 1.0:
            output = np.empty_like(frame)
            self._render(frame, self.base, full, person_mask, edge, output)
        else:
            output = frame.copy()
            if self.base_weight > 0.0:
                self._render(frame, self.base, full, person_mask, edge, self._lit)
                cv2.addWeighted(
                    self._lit, self.base_weight, output, 1.0 - self.base_weight, 0.0, dst=output
                )

        # out = out * (1 - mask_i) + lit_i * mask_i
        for layer in self.layers.values():
            rect = self._visible_rect(layer.mask)
            if rect is None:
                continue
            self._render(frame, layer.look, rect, person_mask, edge, self._lit[self._area(rect)])
            self._blend_patch(output, layer.mask, rect)

        if self.spot_intensity > 0.01:
            self._apply_spot(frame, output)
        if orb is not None:
            self._apply_orb(output, orb, audio.orb_mult if audio else 1.0)
        if self.lantern_level > 0.01:
            self._apply_lantern(output, control.lantern_color, audio.lantern_mult if audio else 1.0)
        # Yüksek ISO kumlanması keskinleştirilmesin: güç karanlıkla birlikte 0'a iner.
        amount = config.SHARPEN_STRENGTH * (1.0 - min(max(low_light, 0.0), 1.0))
        if amount > 0.005:
            self._sharpen(output, amount)
        # Netleştirmeden sonra: kişinin kenar parlaması da bulanıklıkla silinir.
        if person_mask is not None and self.blur_sigma > 0.0:
            self._blur_background(output, person_mask)
        return output

    def _blur_background(self, image, person_mask):
        """Kişiyi net bırakıp arka planı 1/4 çözünürlükte bulanıklaştırır (yerinde).

        Normalize konvolüsyon: blur(arka plan * ağırlık) / blur(ağırlık). Kişi pikselleri
        ortalamaya girmediği için renkleri çevresine hale olarak taşmaz.
        """
        height, width = person_mask.shape
        small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        # Maske 1 piksel genişletilir: kenardaki karışık renkler de dışarıda kalır. Alt sınır,
        # bölmeyi güvenli tutar ve çevresinde arka plan olmayan yerde düz bulanıklığa döner.
        weight = np.maximum(1.0 - cv2.dilate(person_mask, _DILATE), _MIN_WEIGHT)
        blue, green, red = cv2.split(small.astype(np.float32))
        layers = cv2.merge((blue * weight, green * weight, red * weight, weight))
        sigma = self.blur_sigma / config.MASK_SCALE
        size = 2 * int(np.ceil(2.5 * sigma)) + 1
        layers = cv2.GaussianBlur(layers, (size, size), sigma)
        small = cv2.convertScaleAbs(layers[..., :3] / layers[..., 3:])
        blurred = cv2.resize(small, self._size, dst=self._lit, interpolation=cv2.INTER_LINEAR)

        keep, share = self._person, self._person_inverse
        # Açılış/kapanış: 1/4 katmanın kendi yumuşaklığı bir anda belirmesin.
        mix = min(2.0 * self.blur_sigma / config.BACKGROUND_BLUR["SOFT"], 1.0)
        if mix < 1.0:
            share = np.multiply(share, np.float32(mix), out=self._inverse)
            keep = np.subtract(1.0, share, out=self._alpha)
        cv2.blendLinear(image, blurred, keep, share, dst=image)

    def _sharpen(self, image, amount):
        """Hafif unsharp mask: image + s * (image - bulanık). Yerinde değiştirir."""
        # _lit bu noktada boştadır; bulanık kopya için yeniden kullanılır.
        blurred = cv2.GaussianBlur(image, (5, 5), config.SHARPEN_SIGMA, dst=self._lit)
        cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0.0, dst=image)

    def _render(self, frame, look, rect, person_mask, edge, out):
        """rect (1/4 koordinat) alanını verilen görünümle aydınlatıp out'a yazar."""
        area = self._area(rect)
        # Pikseller uint8 doygun aritmetiğiyle işlenir: float32 1080p'de 4-5 kat yavaş.
        # Renk kazancı 1'i aşarsa LUT peak'e bölünür ve vinyet çarpımında geri verilir;
        # böylece kırpma yine vinyetten sonra olur. Ara diziler yeniden kullanılır.
        source = frame[area]
        peak = max(1.0, float(np.max(look.tint)))
        image = cv2.LUT(source, byte_lut(look.gamma, look.tint, peak), dst=self._image[area])
        cv2.multiply(
            image, look.vignette_gain(self._falloff, rect), dst=image, scale=peak / 255.0
        )

        if person_mask is not None:
            front = cv2.LUT(source, byte_lut(look.front_gamma, look.front_tint),
                            dst=self._layer[area])
            alpha = self._person[area]
            image = cv2.blendLinear(
                image, front, self._person_inverse[area], alpha, dst=self._blended[area]
            )
            x, y, w, h = rect
            # Renk 1/4 çözünürlükte uygulanır; tam boyda yalnızca toplama kalır.
            strength = np.float32(config.RIM_STRENGTH)
            both, left, right = (part[y:y + h, x:x + w, None] for part in edge)
            if np.abs(look.rim - look.rim_right).max() < 0.5:
                light = both * (look.rim * strength)
            else:
                light = left * (look.rim * strength) + right * (look.rim_right * strength)
            rim = cv2.resize(
                cv2.convertScaleAbs(light),
                (w * config.MASK_SCALE, h * config.MASK_SCALE),
                interpolation=cv2.INTER_LINEAR,
            )
            cv2.add(image, rim, dst=out)
        else:
            np.copyto(out, image)
        self._lift_shadows(source, look, area, out, self.low_light * look.lift)

    def _lift_shadows(self, source, look, area, out, strength):
        """Karanlıkta ışık alan alanın gölgelerini screen harmanıyla kaldırır (yerinde).

        screen: out + lift * (1 - out). Çarpma kazancından farklı olarak koyu
        piksellerde de ışık ekler; parlak piksellerde doygun olmaz.
        """
        if strength < 0.01:
            return
        lut = screen_lut(config.LOW_LIGHT_SCREEN_STRENGTH * strength, look.tint)
        lift = cv2.LUT(source, lut, dst=self._layer[area])
        inverse = cv2.bitwise_not(out, dst=self._screen[area])
        cv2.multiply(lift, inverse, dst=lift, scale=1.0 / 255.0)
        cv2.add(out, lift, dst=out)

    def _prepare_person(self, person_mask):
        """Kare başına bir kez: tam boy kişi alfası ve 1/4 kenar ışığı haritaları (tümü, sol, sağ)."""
        if person_mask is None:
            return None
        cv2.resize(person_mask, self._size, dst=self._person, interpolation=cv2.INTER_LINEAR)
        np.subtract(1.0, self._person, out=self._person_inverse)

        soft = cv2.GaussianBlur(person_mask, (0, 0), config.RIM_SIGMA)
        gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1)
        # Maske yukarıdan aşağı artıyorsa (gy > 0) üst kenardır; alt kenarlar ışık almaz.
        slope = cv2.magnitude(gx, gy) + 1e-6
        facing = (np.abs(gx) + np.maximum(gy, 0.0)) / slope
        # person_mask ile çarpım, ışığın arka plana taşmasını önler.
        edge = person_mask * np.clip(2.0 * (1.0 - soft), 0.0, 1.0) * np.minimum(facing, 1.0)
        # Sol kenarda (gx > 0) pay 1, sağda (gx < 0) 0; üst kenarda ikisi yumuşakça karışır.
        left = edge * (0.5 + 0.5 * gx / slope)
        return edge, left, edge - left

    def _area(self, rect):
        x, y, w, h = rect
        scale = config.MASK_SCALE
        return slice(y * scale, (y + h) * scale), slice(x * scale, (x + w) * scale)

    @staticmethod
    def _visible_rect(mask):
        rect = cv2.boundingRect((mask > _VISIBLE).view(np.uint8))
        return rect if rect[2] else None

    def _blend_patch(self, output, mask, rect):
        """self._lit'in rect alanını maskeyle output üzerine harmanlar."""
        x, y, w, h = rect
        area = self._area(rect)
        small = mask[y:y + h, x:x + w]
        alpha = cv2.resize(
            np.where(small > _VISIBLE, small, np.float32(0.0)),
            (w * config.MASK_SCALE, h * config.MASK_SCALE),
            dst=self._alpha[area], interpolation=cv2.INTER_LINEAR,
        )
        np.subtract(1.0, alpha, out=self._inverse[area])
        cv2.blendLinear(output[area], self._lit[area], self._inverse[area], alpha, dst=output[area])

    def _apply_spot(self, frame, output):
        """Spot tüm görünümlerin üstüne gelir ve yalnızca ışık alan alanlarda görünür."""
        mask = self._spot_mask()
        if self.base_weight < 1.0:
            lit_area = np.full_like(mask, self.base_weight)
            for layer in self.layers.values():
                lit_area += (1.0 - lit_area) * layer.mask
            mask *= lit_area
        rect = self._visible_rect(mask)
        if rect is None:
            return
        area = self._area(rect)
        cv2.LUT(frame[area], self._spot_lut, dst=self._lit[area])
        # Spot da karanlıkta yüzü gerçekten aydınlatsın (nötr renkli screen).
        self._lift_shadows(frame[area], _SPOT_LOOK, area, self._lit[area], self.low_light)
        self._blend_patch(output, mask, rect)

    def _apply_orb(self, output, orb, mult=1.0):
        """Topun etrafında gaussian bir ışık: önce çarpma (doku korunur), sonra screen (gölge kalkar).

        Yalnızca topun kutusunda, uint8 doygun aritmetiğiyle çalışır:
        out += out * L * gain; out += (255 - out) * L * screen   (L: renkli gaussian, 0..1)
        """
        x, y, color, intensity, *extra = orb
        portal, pulse = extra if extra else (0.0, 0.0)
        # Portalda yarıçap ~210 px'e açılır ve hafif nabız atar; geçiş sırasında iki kernel harmanlanır.
        scaled = abs(mult - 1.0) > 0.01  # ses: parlama yarıçapı da nabız atar
        intensity *= mult
        # Yalnızca kullanılacak kernel ölçeklenir (portal 0 ya da 1 iken tek resize).
        if portal < 0.98:
            small = self._scaled_kernel(self._orb_kernel, mult) if scaled else self._orb_kernel
            self._orb_pass(output, x, y, color, intensity * (1.0 - portal), small)
        if portal > 0.02:
            big = (self._scaled_kernel(self._orb_portal_kernel, mult) if scaled
                   else self._orb_portal_kernel)
            self._orb_pass(output, x, y, color, intensity * portal * (1.0 + pulse), big)

    @staticmethod
    def _scaled_kernel(kernel, scale):
        size = int(kernel.shape[0] * scale) | 1
        return cv2.resize(kernel, (size, size), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _orb_pass(output, x, y, color, intensity, kernel_full):
        radius = kernel_full.shape[0] // 2
        height, width = output.shape[:2]
        cx, cy = int(x), int(y)
        x1, y1 = max(cx - radius, 0), max(cy - radius, 0)
        x2, y2 = min(cx + radius + 1, width), min(cy + radius + 1, height)
        if x2 <= x1 or y2 <= y1 or intensity < 0.01:
            return
        area = output[y1:y2, x1:x2]
        kernel = kernel_full[y1 - (cy - radius):y2 - (cy - radius),
                             x1 - (cx - radius):x2 - (cx - radius)]
        # Renk en parlak kanala göre normalize edilir: ışığın rengi kalır, şiddeti yoğunlukla gelir.
        peak = max(max(color), 1.0)
        scale = min(intensity, 1.4) * 255.0 / peak
        light = cv2.multiply(kernel, (color[0] * scale, color[1] * scale, color[2] * scale, 0.0),
                             scale=1.0 / 255.0)
        gain = cv2.multiply(area, light, scale=config.ORB_LIGHT_GAIN / 255.0)
        cv2.add(area, gain, dst=area)
        inverse = cv2.bitwise_not(area)
        lift = cv2.multiply(inverse, light, scale=config.ORB_LIGHT_SCREEN / 255.0)
        cv2.add(area, lift, dst=area)

    def _update_lantern(self, control, width, height):
        """El Feneri: kısılma/açılma, el takibi ve avuç açılınca 0.40 sn'lik dağılma animasyonu."""
        now = self._clock()
        if control.lantern:
            if self._lantern_state != "on" and self.lantern_level < 0.02:
                self.lantern_position = control.lantern_point or self.lantern_position
            self._lantern_state = "on"
            self.lantern_radius = float(config.LANTERN_RADIUS)
            if control.lantern_point is not None:
                self.lantern_position = tuple(
                    _ema(c, t, config.LANTERN_EMA_POSITION)
                    for c, t in zip(self.lantern_position, control.lantern_point)
                )
            self.lantern_level = _ema(self.lantern_level, 1.0, config.LANTERN_EMA_LEVEL)
            return
        if self._lantern_state == "on":
            if control.lantern_disperse:
                self._lantern_state, self._disperse_start = "disperse", now
            else:
                self._lantern_state = "fade"
        if self._lantern_state == "disperse":
            t = min((now - self._disperse_start) / config.LANTERN_DISPERSE_SECONDS, 1.0)
            ease = t * t * (3.0 - 2.0 * t)
            far = float(np.hypot(width, height))
            self.lantern_radius = config.LANTERN_RADIUS + (far - config.LANTERN_RADIUS) * ease
            self.lantern_level = 1.0 - ease
            if t >= 1.0:
                self._lantern_state, self.lantern_level = "off", 0.0
        elif self._lantern_state == "fade":
            self.lantern_level = _ema(self.lantern_level, 0.0, config.LANTERN_EMA_LEVEL)
            if self.lantern_level < 0.01:
                self._lantern_state, self.lantern_level = "off", 0.0
        else:
            self.lantern_level = 0.0

    def _lantern_mask(self, x1, y1, x2, y2, cx, cy, radius):
        """ROI için 1/4 çözünürlükte hesaplanıp büyütülen demet maskesi (float32, 0..1)."""
        w, h = x2 - x1, y2 - y1
        sw, sh = max(w // config.MASK_SCALE, 1), max(h // config.MASK_SCALE, 1)
        xs = x1 + (np.arange(sw, dtype=np.float32) + 0.5) * (w / sw)
        ys = y1 + (np.arange(sh, dtype=np.float32) + 0.5) * (h / sh)
        d = np.sqrt((xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2) / radius
        m = np.clip((1.0 - d) / 0.8, 0.0, 1.0)  # çekirdekte tam, kenara doğru yumuşak koni
        m = m * m * (3.0 - 2.0 * m)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)

    def _apply_lantern(self, output, color, mult=1.0):
        """Odayı taban seviyesine kısar, el etrafında odaklı renkli demet bırakır (yalnızca demet kutusunda)."""
        level, radius = self.lantern_level, self.lantern_radius * mult
        height, width = output.shape[:2]
        cx, cy = int(self.lantern_position[0]), int(self.lantern_position[1])
        half = int(radius) + 1
        x1, y1 = max(cx - half, 0), max(cy - half, 0)
        x2, y2 = min(cx + half + 1, width), min(cy + half + 1, height)
        if x2 <= x1 or y2 <= y1:
            cv2.convertScaleAbs(output, alpha=1.0 - level * (1.0 - config.LANTERN_FLOOR), dst=output)
            return
        scene = output[y1:y2, x1:x2].copy()
        cv2.convertScaleAbs(output, alpha=1.0 - level * (1.0 - config.LANTERN_FLOOR), dst=output)
        mask = self._lantern_mask(x1, y1, x2, y2, cx, cy, radius)
        area = output[y1:y2, x1:x2]
        # Demetin içinde oda ışığı kısılmadan görünür: dim*(1-m) + scene*m
        cv2.blendLinear(area, scene, 1.0 - mask, mask, dst=area)
        # Renkli parlak çekirdek: topun ışığındaki gibi önce çarpma, sonra screen
        color = color or (235, 245, 255)
        peak = max(max(color), 1.0)
        strength = min(level * mult, 1.0) * 255.0 / peak
        core = cv2.convertScaleAbs(mask * mask, alpha=255.0)
        light = cv2.multiply(cv2.merge([core] * 3),
                             (color[0] * strength, color[1] * strength, color[2] * strength, 0.0),
                             scale=1.0 / 255.0)
        gain = cv2.multiply(area, light, scale=config.LANTERN_GLOW / 255.0)
        cv2.add(area, gain, dst=area)
        lift = cv2.multiply(cv2.bitwise_not(area), light, scale=0.5 * config.LANTERN_GLOW / 255.0)
        cv2.add(area, lift, dst=area)

    def _update(self, control, audio=None):
        """Tüm ışık değerlerini ve bölge maskelerini hedefe doğru EMA ile yaklaştırır."""
        self._update_lantern(control, *self._size)
        # Mod değişimi yavaş, dimmer ise elin hareketini daha yakından izler.
        dimming = control.gesture.value == "dimmer"
        alpha = config.EMA_DIMMER if dimming else config.EMA_MODE
        off = control.lights_off
        goal = config.BACKGROUND_BLUR[control.bokeh]
        self.blur_sigma = _ema(self.blur_sigma, goal, config.EMA_BLUR)
        if goal == 0.0 and self.blur_sigma < 0.1:
            self.blur_sigma = 0.0
        if audio is not None and off:
            audio = None
        base_mode, brightness = resolve_mode(control), control.dimmer
        if audio is not None:
            alpha = max(alpha, config.AUDIO_LIGHT_EMA)
            brightness = _audio_brightness(brightness, audio.base_mult)
            if audio.color is not None:
                base_mode = custom_mode(audio.color)
        self.base.update(base_mode, brightness, off, alpha, control.split_rim)
        self._update_layers(control, alpha, audio)

        if control.spot_center is not None:
            radius = control.spot_radius or config.SPOT_RADIUS
            if self.spot_intensity < 0.02:
                # Sönük spot eski yerinden kayarak gelmesin.
                self.spot_position = control.spot_center
                self.spot_radius = radius
            else:
                self.spot_position = tuple(
                    _ema(current, target, config.EMA_SPOT_POSITION)
                    for current, target in zip(self.spot_position, control.spot_center)
                )
                self.spot_radius = _ema(self.spot_radius, radius, config.EMA_SPOT_RADIUS)
        self.spot_intensity = _ema(
            self.spot_intensity, 1.0 if control.spot_active else 0.0, config.EMA_SPOT_INTENSITY
        )

    def _update_layers(self, control, alpha, audio=None):
        for layer in self.layers.values():
            layer.alive = False
        for index, region in enumerate(control.regions):
            if not region.enabled:
                continue  # kapalı bölge: ışık yok (ses modunda da); katman söner, ayarlar korunur
            key = (region.id, region.bbox)
            mode = resolve_mode(control, region)
            brightness = region.brightness
            if audio is not None:
                if audio.color is not None:
                    mode = custom_mode(audio.color)
                if index < len(audio.region_mult):
                    brightness = _audio_brightness(brightness, audio.region_mult[index])
            layer = self.layers.get(key)
            if layer is None:
                # Tam kareden ilk bölgeye geçerken bölgenin içi sönüp yanmasın.
                layer = self.layers[key] = _Layer(
                    self._target_mask(region.bbox),
                    _Look(mode, brightness, control.lights_off, control.split_rim),
                    visible_now=self.base_weight >= 1.0,
                )
            layer.alive = True
            layer.look.update(mode, brightness, control.lights_off, alpha, control.split_rim)

        for key, layer in list(self.layers.items()):
            goal = layer.target if layer.alive else 0.0
            layer.mask = _ema(layer.mask, goal, config.EMA_ROI)
            if not layer.alive and layer.mask.max() <= _VISIBLE:
                del self.layers[key]

        goal = 0.0 if control.regions else 1.0
        self.base_weight = _ema(self.base_weight, goal, config.EMA_ROI)
        if abs(self.base_weight - goal) < _VISIBLE:
            self.base_weight = goal

    def _target_mask(self, bbox):
        small = (self._size[1] // config.MASK_SCALE, self._size[0] // config.MASK_SCALE)
        target = np.zeros(small, np.float32)
        x1, y1, x2, y2 = (round(v / config.MASK_SCALE) for v in bbox)
        target[y1:y2 + 1, x1:x2 + 1] = 1.0
        return cv2.GaussianBlur(target, (0, 0), config.ROI_FEATHER_SIGMA)

    @staticmethod
    def _bake_orb_kernel(radius=None):
        """Işık topunun 3 kanallı uint8 gaussian haritası (açılışta bir kez)."""
        radius = int(config.ORB_LIGHT_RADIUS if radius is None else radius)
        axis = np.arange(-radius, radius + 1, dtype=np.float32)
        d2 = (axis[None, :] ** 2 + axis[:, None] ** 2) / radius ** 2
        # Yumuşak gaussian; kenarda tam sıfıra iner (kutu kenarı belli olmasın)
        value = np.exp(-d2 * 4.5) * np.clip(1.0 - d2, 0.0, 1.0)
        return cv2.merge([np.round(value * 255.0).astype(np.uint8)] * 3)

    def _build_grid(self, width, height):
        self._size = (width, height)
        self._image, self._layer, self._blended = (
            np.empty((height, width, 3), np.uint8) for _ in range(3)
        )
        self._lit = np.empty((height, width, 3), np.uint8)
        self._screen = np.empty((height, width, 3), np.uint8)
        self._alpha, self._inverse, self._person, self._person_inverse = (
            np.empty((height, width), np.float32) for _ in range(4)
        )
        small_w, small_h = width // config.MASK_SCALE, height // config.MASK_SCALE
        self._x = np.arange(small_w, dtype=np.float32) * config.MASK_SCALE
        self._y = np.arange(small_h, dtype=np.float32) * config.MASK_SCALE
        dx = (self._x - width / 2) / (width / 2)
        dy = (self._y - height / 2) / (height / 2)
        # Merkezde 0, köşelerde 1
        self._falloff = (dx[None, :] ** 2 + dy[:, None] ** 2) / 2.0
        self.layers = {}

    def _spot_mask(self):
        cx, cy = self.spot_position
        scale = -0.5 / self.spot_radius ** 2
        mask = np.outer(
            np.exp(scale * (self._y - cy) ** 2), np.exp(scale * (self._x - cx) ** 2)
        )
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        return mask * np.float32(self.spot_intensity)
