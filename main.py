"""Kamera döngüsü. L: kilit, 0: arka planı düzenle, Tab/1-9: bölge seç, oklar: seçili bölgeyi kaydır, Shift+oklar: genişliğini/yüksekliğini değiştir, Z: seçili bölgeyi sil, R: tüm bölgeleri sil, V: sanal kamera, F: arka plan bulanıklığı, G: çift renkli kenar ışığı, E: kişi arkası ses katmanı, P: parçacık teması (Işık Paslaşma), Q: iki el arası plazma arkı, W: ışıkla çizim, H: durum kapsülünü ve alt kısayol şeridini gizle, D: el iskeleti, poz etiketi ve eşik göstergesi, K/?: ayrı yardım penceresi, B: landmark kaydı, F1-F5: sahne preseti yükle, Shift+F1-F5: kaydet, ESC: çıkış."""

import sys

import cli


def enable_dpi_awareness():
    """Windows pencereleri %125/%150 ekran ölçeğinde bulanık büyütmesin. İlk pencereden önce çağrılır."""
    if sys.platform != "win32":
        return
    import ctypes
    for attempt in (
            lambda: ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)),  # monitör başına, v2
            lambda: ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0,  # Windows 8.1
            lambda: ctypes.windll.user32.SetProcessDPIAware()):
        try:
            if attempt():
                return
        except (AttributeError, OSError):
            pass  # bu Windows sürümünde yok


if __name__ == "__main__":
    # Aşağıdaki modüller config'i okumadan önce: ölçekli sabitler seçilen çözünürlükle hesaplansın.
    _args = cli.parse_args()
    cli.apply_environment(_args)
    if not _args.headless:
        enable_dpi_awareness()

import contextlib
import gc
import logging
import os
import signal
import threading
import time

import cv2

import config
import presets
from app_config import AppConfig
from commands import ENTER, ESC, TAB, build_command_registry
from logging_setup import configure_logging

logger = logging.getLogger(__name__)
from detector import (AsyncPersonSegmenter, GestureStateMachine, HandTracker,
                      LatestFrameWorker, PersonSegmenter, keep_snaps)
from recorder import LandmarkRecorder
from audio import AudioReactiveAnalyzer
from effects import (AudioLightMapper, AudioWaveVisualizer, BackAuraSystem,
                     LightOrbSystem, LightPaintSystem, PlasmaArcSystem, theme_color)
# Bir kısmı burada kullanılmaz; main.draw_hud, main.px gibi erişimler için içe aktarılı tutulur.
from hud import (FONT, ORB_HINT, append_shortcut_bar, audio_hud_text, draw_audio_debug, draw_audio_meter,
                 draw_color_wheel, draw_debug_block, draw_framing, draw_help, draw_hold,
                 draw_hover, draw_hud, draw_notice, draw_orb_speed, draw_pose_label, draw_rec,
                 draw_region_toolbar, draw_regions, edit_notice, fit_text, help_lines, put_text, px,
                 render_help_window, shortcut_items, text_width)
from lighting import VirtualLightingEngine
from presets import decode_preset_key, shift_pressed
from virtual_cam import VirtualCamera

# Kare döngüsü çok küçük geçici nesne üretir; sık gen0 çöp toplama p95 kare süresini sıçratır.
gc.set_threshold(30000, 20, 20)

WINDOW = "Virtual Lighting"
HELP_WINDOW = "Virtual Lighting - Help"
PREVIEW_WIDTH = 1280  # açılıştaki pencere genişliği (%100 ekran ölçeğinde); büyütülürse tam çözünürlük görünür
HELP_SIZE = (520, 560)  # yardım penceresinin açılış boyutu (%100 ekran ölçeğinde)


def open_camera():
    camera = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    # MJPG olmadan birçok webcam 720p'de düşük FPS verir.
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, 30)
    # Eski kareler kuyrukta birikmesin.
    if not camera.set(cv2.CAP_PROP_BUFFERSIZE, 1):
        logger.info("Not: kamera sürücüsü tampon boyutu ayarını desteklemiyor.")
    if camera.isOpened():
        code = int(camera.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((code >> shift) & 0xFF) for shift in (0, 8, 16, 24))
        logger.info("Kamera ayarı: %dx%d %s (istenen %dx%d MJPG)",
                    int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    fourcc if fourcc.isalnum() else "?",
                    config.FRAME_WIDTH, config.FRAME_HEIGHT)
    return camera


def fit_frame(frame):
    """Kameranın karesini çıktı boyutuna getirir; en-boy oranını bozmadan ortadan kırpar."""
    target_w, target_h = config.FRAME_WIDTH, config.FRAME_HEIGHT
    height, width = frame.shape[:2]
    if (width, height) == (target_w, target_h):
        return frame
    if width * target_h > height * target_w:
        cropped = height * target_w // target_h
        left = (width - cropped) // 2
        frame = frame[:, left:left + cropped]
    else:
        cropped = width * target_h // target_w
        top = (height - cropped) // 2
        frame = frame[top:top + cropped]
    method = cv2.INTER_AREA if frame.shape[1] > target_w else cv2.INTER_LINEAR
    return cv2.resize(frame, (target_w, target_h), interpolation=method)


def report_frame_size(frame):
    height, width = frame.shape[:2]
    if (width, height) == (config.FRAME_WIDTH, config.FRAME_HEIGHT):
        logger.info("Kameradan gelen kare: %dx%d (büyütme yok)", width, height)
    elif width < config.FRAME_WIDTH or height < config.FRAME_HEIGHT:
        logger.warning("UYARI: kamera %dx%d veriyor; çıktı %dx%d boyutuna büyütülüyor (upscale). "
                       "Bu gerçek detay eklemez.", width, height, config.FRAME_WIDTH, config.FRAME_HEIGHT)
    else:
        logger.info("Kameradan gelen kare: %dx%d; %dx%d boyutuna küçültülüyor",
                    width, height, config.FRAME_WIDTH, config.FRAME_HEIGHT)


class FrameReader:
    """Kamerayı ayrı iş parçacığında okur ve her zaman en yeni kareyi verir.

    1080p'de JPEG çözme, büyütme ve ayna işlemi ışık işlemeyle aynı anda yürür.
    """

    TIMEOUT = 10.0  # bu süre kare gelmezse kamera kopmuş sayılır

    def __init__(self, camera):
        self._camera = camera
        self._ready = threading.Condition()
        self._frame = None
        self._ended = False
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def read(self):
        """Yeni kareyi bekleyip döndürür; kamera kareyi veremiyorsa None."""
        with self._ready:
            self._ready.wait_for(lambda: self._frame is not None or self._ended, self.TIMEOUT)
            frame, self._frame = self._frame, None
            return frame

    def close(self):
        self._closed = True
        self._thread.join(self.TIMEOUT)

    def _run(self):
        reported = False
        try:
            while not self._closed:
                ok, frame = self._camera.read()
                if not ok:
                    break
                if not reported:
                    reported = True
                    report_frame_size(frame)
                frame = fit_frame(frame)
                if config.MIRROR:
                    frame = cv2.flip(frame, 1)
                with self._ready:
                    self._frame = frame
                    self._ready.notify()
        finally:
            with self._ready:
                self._ended = True
                self._ready.notify()


class LowLightMeter:
    """Ortalama parlaklıktan 0 (aydınlık) .. 1 (karanlık) düşük ışık faktörü üretir.

    Parlaklık her LOW_LIGHT_CHECK_INTERVAL karede bir, kareden seyrek örneklenerek
    ölçülür (maliyeti ihmal edilebilir); faktör her karede EMA ile hedefe kayar.
    """

    _LUMA = (0.114, 0.587, 0.299)  # B, G, R

    def __init__(self):
        self.factor = 0.0
        self.mean_luma = 255.0
        self._target = 0.0
        self._frames = 0

    def update(self, frame):
        if not config.AUTO_LOW_LIGHT:
            return 0.0
        if self._frames % config.LOW_LIGHT_CHECK_INTERVAL == 0:
            # Her 16. piksel yeterli bir örnektir: 1280x720'de ~3600 piksel.
            means = cv2.mean(frame[::16, ::16])[:3]
            self.mean_luma = sum(w * m for w, m in zip(self._LUMA, means))
            t = (config.LOW_LIGHT_LUMA_THRESHOLD - self.mean_luma) / config.LOW_LIGHT_RANGE
            t = min(max(t, 0.0), 1.0)
            self._target = t * t * (3.0 - 2.0 * t)  # smoothstep
        self._frames += 1
        self.factor += config.EMA_LOW_LIGHT * (self._target - self.factor)
        if self.factor < 0.005 and self._target == 0.0:
            self.factor = 0.0
        return self.factor


def screen_info():
    """(ekran ölçeği, kullanılabilir genişlik, yükseklik): ana ekran, görev çubuğu hariç, piksel."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        area = wintypes.RECT()
        try:
            user32 = ctypes.windll.user32
            if user32.SystemParametersInfoW(0x30, 0, ctypes.byref(area), 0):  # SPI_GETWORKAREA
                return user32.GetDpiForSystem() / 96, area.right - area.left, area.bottom - area.top
        except (AttributeError, OSError):
            pass
    return 1.0, 1920, 1040


def first_size(width, height, limit=None):
    """Pencerenin açılış boyutu: ekran ölçeğiyle büyür, orantısını koruyarak ekrana sığar.

    limit: en büyük genişlik; görüntü kendi boyutundan fazla büyütülüp bulanıklaşmasın.
    """
    scale, screen_w, screen_h = screen_info()
    factor = min(scale, limit / width) if limit else scale
    # Başlık çubuğu ve kenarlıklar için pay
    factor = min(factor, (screen_w - 24 * scale) / width, (screen_h - 48 * scale) / height)
    return round(width * factor), round(height * factor)


def fit_window(shape, width=None):
    """Önizleme penceresini görüntünün en-boy oranına getirir (şerit açılıp kapanınca esnemesin)."""
    width = width or cv2.getWindowImageRect(WINDOW)[2]
    if width > 0:
        cv2.resizeWindow(WINDOW, width, round(width * shape[0] / shape[1]))


_WIN_LEFT, _X11_LEFT = 0x25, 0xFF51  # iki sistemde de sıra: sol, yukarı, sağ, aşağı
_ARROWS = ((-1, 0), (0, -1), (1, 0), (0, 1))


def decode_arrow_key(key_ex, shift_down=False):
    """cv2.waitKeyEx kodunu (dx, dy, Shift basılı mı) üçlüsüne çevirir; ok tuşu değilse None.

    Windows HighGUI sanal tuş kodunu << 16 verir; X11'de tuş alt 16 bitte, değiştiriciler üsttedir.
    """
    if key_ex <= 0xFF:  # ASCII tuşlar ve "tuş yok" (-1)
        return None
    low = key_ex & 0xFFFF
    index = low - _X11_LEFT if low else (key_ex >> 16) - _WIN_LEFT
    if not 0 <= index < len(_ARROWS):
        return None
    return (*_ARROWS[index], bool(shift_down or (low and key_ex & 0x10000)))


class RegionMouse:
    """Önizlemede fareyle bölge seçme, taşıma ve boyutlandırma (cv2.setMouseCallback işlevi).

    OpenCV geri çağrıyı waitKey içinde, ana iş parçacığında ve görüntü koordinatıyla yapar.
    """

    def __init__(self, machine):
        self._machine = machine
        self._active = False
        self._size = (config.FRAME_WIDTH, config.FRAME_HEIGHT)

    def configure(self, active, frame_size):
        """Her karede: HUD görünür ve LIGHTING açıkken etkin; frame_size şeritsiz kamera karesidir."""
        self._active, self._size = active, frame_size
        if not active:
            self._machine.end_drag()

    def __call__(self, event, x, y, flags, _param=None):
        if not self._active:
            return
        shift, ctrl = bool(flags & cv2.EVENT_FLAG_SHIFTKEY), bool(flags & cv2.EVENT_FLAG_CTRLKEY)
        on_frame = 0 <= x < self._size[0] and 0 <= y < self._size[1]  # alt kısayol şeridi sayılmaz
        if event == cv2.EVENT_LBUTTONDOWN:
            if on_frame:
                self._machine.begin_drag(x, y)
        elif event == cv2.EVENT_MOUSEWHEEL:
            if on_frame:  # flags'in üst 16 biti işaretli dönüş miktarıdır, bir tık 120
                axis = None if shift == ctrl else "width" if shift else "height"
                self._machine.scale_selected(x, y, (flags >> 16) / 120, self._size, axis)
        elif event == cv2.EVENT_LBUTTONUP:
            self._machine.drag_to(x, y, self._size, keep_ratio=shift)
            self._machine.end_drag()
        elif event == cv2.EVENT_MOUSEMOVE:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                self._machine.drag_to(x, y, self._size, keep_ratio=shift)
            else:
                self._machine.end_drag()  # düğme pencere dışında bırakılmış


class HelpWindow:
    """K/? ile açılan, taşınıp boyutlandırılabilen ayrı yardım penceresi."""

    def __init__(self):
        self.is_open = False
        self._size = None  # son boyut; yeniden açılınca korunur
        self._drawn = None  # penceredeki görüntünün (mod, genişlik, yükseklik) bilgisi

    def _sync(self):
        """Kullanıcı pencereyi X ile kapattıysa durumu günceller."""
        if self.is_open and cv2.getWindowProperty(HELP_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            self.is_open = False
        return self.is_open

    def toggle(self, orb_mode):
        if self._sync():
            self.is_open = False
            cv2.destroyWindow(HELP_WINDOW)
            return
        cv2.namedWindow(HELP_WINDOW, cv2.WINDOW_NORMAL)
        self._size = self._size or first_size(*HELP_SIZE)
        cv2.resizeWindow(HELP_WINDOW, *self._size)
        self.is_open, self._drawn = True, None
        self.update(orb_mode)

    def update(self, orb_mode):
        """Her karede çağrılır; yalnızca mod veya pencere boyutu değiştiyse yeniden çizer."""
        if not self._sync():
            return
        width, height = cv2.getWindowImageRect(HELP_WINDOW)[2:]
        if width < 1 or height < 1 or (orb_mode, width, height) == self._drawn:
            return  # simge durumunda ya da değişiklik yok
        self._size, self._drawn = (width, height), (orb_mode, width, height)
        cv2.imshow(HELP_WINDOW, render_help_window(orb_mode, self._size))


def set_orb_mode(orb, tracker, machine, enabled):
    """Işık Paslaşma modunu açar/kapatır: 4 el algılama ve hareket çakışmalarının bastırılması."""
    orb.set_enabled(enabled)
    tracker.wide = enabled
    machine.set_orb_mode(enabled)


def render_scene(engine, orb, frame, control, hands, dt, person_mask=None,
                 low_light=0.0, audio_mod=None, audio_state=None, back_aura=None, plasma=None,
                 paint=None):
    """Efekt fiziğini ilerletir, kareyi aydınlatır ve efektleri çizer; temiz (HUD'suz) kareyi döndürür.

    Katman sırası: aydınlatılmış arka plan, kişi arkası katman, kişi, plazma arkı, ışıkla çizim ve
    ORB PASS (top, kristaller, kelebekler ve parçacıklar).
    Top ve ark önce güncellenir: çevre ışığı ve kaynağı aynı karede aynı konumdadır.
    """
    orb.update(dt, control, hands, (frame.shape[1], frame.shape[0]))
    control.orb_status = orb.status
    light = orb.light_source
    if plasma is not None:
        plasma.update(dt, control, hands, audio_state)
        light = light or plasma.light_source  # tek çevre ışığı vardır, öncelik topundur
    output = engine.apply(frame, control, person_mask, low_light, light, audio_mod)
    if back_aura is not None:
        back_aura.update(dt, control, person_mask, audio_state)
        back_aura.draw(output, person_mask, engine.lantern_level)  # fener odayı karartırken söner
    if plasma is not None:
        plasma.draw(output)
    if paint is not None:
        paint.update(dt, control, hands, audio_state)
        paint.draw(output)
    orb.draw(output, audio_state)
    return output


def parse_args(argv=None):
    """Komut satırı; verilmeyen kamera, ses kaynağı ve görüntü arka ucu config'ten gelir."""
    args = cli.parse_args(argv)
    if args.camera is None:
        args.camera = config.CAMERA_INDEX
    if args.audio_source is None:
        args.audio_source = config.AUDIO_SOURCE
    if getattr(args, "vision_backend", None) is None:
        args.vision_backend = config.VISION_BACKEND
    if getattr(args, "segmenter", None) is None:
        args.segmenter = config.SEGMENTER_BACKEND
    return args


class AppController:
    """Kamera döngüsünün yaşam döngüsünü, alt sistemlerini, önizlemesini ve komutlarını yönetir."""

    def __init__(self, args, app_config: AppConfig | None = None):
        self.args = args
        self.cfg = app_config or AppConfig.from_args(args)
        self.headless = args.headless
        self.want_vcam = self.cfg.camera.virtual_cam_enabled
        self.stop = threading.Event()

        self.camera = open_camera()
        if not self.camera.isOpened():
            self.camera.release()
            raise SystemExit(f"Camera {config.CAMERA_INDEX} could not be opened.")

        self.tracker = HandTracker()
        self.segmenter = AsyncPersonSegmenter() if config.SEGMENTATION_ASYNC else PersonSegmenter()
        self.recorder = LandmarkRecorder()
        self.tracker.recorder = self.recorder
        self.help_window = HelpWindow()
        self.audio = AudioReactiveAnalyzer()
        self.audio_map = AudioLightMapper()
        self.audio_wave = AudioWaveVisualizer()
        self.audio_on = False
        self.audio_dt_mark = time.perf_counter()
        self.engine = VirtualLightingEngine()
        self.machine = GestureStateMachine()
        self.mouse = RegionMouse(self.machine)
        self.vcam = VirtualCamera()
        self.detection = LatestFrameWorker(self.tracker.process, keep_snaps)
        self.reader = FrameReader(self.camera)
        self.meter = LowLightMeter()
        self.orb = LightOrbSystem()
        self.back_aura = BackAuraSystem()
        self.plasma = PlasmaArcSystem()
        self.paint = LightPaintSystem()

        self.hands = []
        self.show_skeleton = True
        self.show_hud = True
        self.fps = 0.0
        self._was_locked = None
        self._region_count = 0
        self._window_shape = None
        self._low_light_on = False
        self._previous = self._last_effect = time.perf_counter()
        set_orb_mode(self.orb, self.tracker, self.machine, args.orb)
        self._commands = build_command_registry(self)

    # ---- Tercihler, presetler ve komut işleyicileri ----

    def set_audio(self, enabled):
        if enabled == self.audio_on:
            return
        self.audio_on = enabled
        if enabled:
            self.audio.start()
            self.audio_dt_mark = time.perf_counter()
        else:
            self.audio.stop()

    def set_preferences(self, particle_theme, audio_enabled, audio_style):
        """Presetin ControlState dışında kalan tercihleri."""
        self.orb.particles.set_theme(particle_theme)
        self.audio_map.set_style(audio_style)
        self.set_audio(audio_enabled)

    def report_preset(self, slot, result):
        self.machine.notify(f"PRESET {slot} {result}")
        logger.info("Preset %s: %s", slot, result)

    def save_slot(self, slot, frame_size):
        scene = presets.capture_scene(self.machine.state, frame_size, self.orb.particles.theme,
                                      self.audio_on, self.audio_map.style_name)
        try:
            presets.save_preset(slot, scene)
        except OSError as error:
            logger.warning("UYARI: preset %s yazılamadı: %s", slot, error)
            self.report_preset(slot, "SAVE FAILED")
        else:
            self.report_preset(slot, "SAVED")

    def load_slot(self, slot, frame_size):
        scene = presets.load_preset(slot)
        if scene is None:
            result = "INVALID" if os.path.exists(presets.preset_path(slot)) else "EMPTY"
            self.report_preset(slot, result)
            return
        before = (self.orb.particles.theme, self.audio_on, self.audio_map.style_name)
        values = {name: scene[name] for name in ("lights_off", "dimmer", "custom_rgb", "bokeh",
                                                 "back_aura", "split_rim")}
        values["mode_index"] = config.MODES.index(presets.mode_named(scene["mode_name"]))
        self.machine.load_scene(values, presets.scene_regions(scene, frame_size), f"preset{slot}",
                                lambda: self.set_preferences(*before))
        self.set_preferences(scene["particle_theme"], scene["audio_on"], scene["audio_style"])
        self.report_preset(slot, "LOADED")

    def toggle_skeleton(self):
        self.show_skeleton = not self.show_skeleton

    def toggle_hud(self):
        self.show_hud = not self.show_hud

    def toggle_help(self):
        self.help_window.toggle(self.orb.enabled)

    def cycle_back_aura(self):
        logger.info("Kisi arkasi katman: %s", self.machine.state.cycle_back_aura())

    def toggle_plasma(self):
        logger.info("Plazma arki: %s", "ACIK" if self.plasma.toggle() else "KAPALI")

    def cycle_bokeh(self):
        logger.info("Arka plan bulanikligi: %s", self.machine.state.cycle_bokeh())

    def toggle_split_rim(self):
        self.machine.state.split_rim = not self.machine.state.split_rim
        logger.info("Cift renkli kenar isigi: %s", "ACIK" if self.machine.state.split_rim else "KAPALI")

    def toggle_audio(self):
        self.set_audio(not self.audio_on)
        logger.info("Ses tepkili isik: %s", "ACIK" if self.audio_on else "KAPALI")

    def toggle_audio_source(self):
        if self.audio_on:
            logger.info("Ses kaynagi: %s", self.audio.toggle_source())
            self.audio_dt_mark = time.perf_counter()

    def cycle_audio_style(self):
        if self.audio_on:
            logger.info("Ses stili: %s", self.audio_map.cycle_style())

    def toggle_recorder(self):
        if self.recorder.active:
            logger.info("Kayıt durduruldu: %s", self.recorder.stop())
        else:
            self.recorder.start()
            logger.info("Kayıt başladı (%.0f sn)", config.RECORD_SECONDS)

    def toggle_orb_mode(self):
        set_orb_mode(self.orb, self.tracker, self.machine, not self.orb.enabled)
        logger.info("Mod: %s", "ORB PASS" if self.orb.enabled else "LIGHTING")

    def toggle_vcam(self):
        self.want_vcam = not self.vcam.active  # açma bir sonraki karede yapılır
        if not self.want_vcam:
            self.vcam.close()

    def cycle_particle_theme(self):
        self.machine.notify(f"PARTICLES: {self.orb.particles.cycle_theme()}")

    def clear_orb_scene(self):
        self.orb.clear()
        self.plasma.close()
        self.paint.clear()  # LIGHTING'de çizilip ekranda kalan izler

    def cycle_paint(self):
        logger.info("Isikla cizim: %s", self.machine.state.cycle_paint())

    def clear_paint_if_painting(self):
        if self.machine.state.painting:
            self.paint.clear()

    def undo_lighting(self):
        if self.machine.state.painting and self.paint.undo_stroke():
            self.machine.notify("UNDO STROKE")
        else:
            self.machine.undo()

    # ---- Kare işleme adımları ----

    def _ensure_vcam(self, frame):
        if self.want_vcam and not self.vcam.active:
            self.want_vcam = self.vcam.start(frame.shape[1], frame.shape[0])
            if self.want_vcam and self.headless:
                logger.info("Arka planda çalışıyor. Çıkmak için Ctrl+C.")

    def _update_low_light(self, frame):
        low_light = self.meter.update(frame)
        self.tracker.low_light_factor = low_light
        if (low_light > config.LOW_LIGHT_ON) != self._low_light_on and (
            low_light > config.LOW_LIGHT_ON or low_light < config.LOW_LIGHT_OFF
        ):
            self._low_light_on = low_light > config.LOW_LIGHT_ON
            logger.info("Düşük ışık modu: %s (parlaklık %.0f)",
                        "AÇIK" if self._low_light_on else "KAPALI", self.meter.mean_luma)
        return low_light

    def _poll_hands(self, frame):
        self.detection.submit(frame)
        control = self.machine.state
        latest = self.detection.poll()
        if latest is not None:
            self.hands = latest
            control = self.machine.update(self.hands, (frame.shape[1], frame.shape[0]))
            if control.mode_switch:  # 3 parmak: LIGHTING <-> ORB_PASS
                control.mode_switch = False
                set_orb_mode(self.orb, self.tracker, self.machine, not self.orb.enabled)
                logger.info("Mod: %s (3 parmak)", "ORB PASS" if self.orb.enabled else "LIGHTING")
                control = self.machine.state
        if control.lantern or self.engine.lantern_level > 0.0:
            control.lantern_color = theme_color(control) or (235, 245, 255)
        return control

    def _step_audio(self, control):
        if not self.audio_on:
            self.orb.set_audio(None, 0.0)
            return None, None
        audio_state = self.audio.get_state()
        audio_now = time.perf_counter()
        audio_step = audio_now - self.audio_dt_mark
        audio_mod = self.audio_map.update(audio_state, len(control.regions), audio_step)
        self.audio_dt_mark = audio_now
        self.orb.set_audio(audio_state, audio_step, self.audio_map.style_name == "BEAT")
        return audio_mod, audio_state

    def _log_headless_state(self, control):
        if control.locked != self._was_locked:
            self._was_locked = control.locked
            logger.info("Kilit: %s", "LOCKED" if self._was_locked else "ACTIVE")
        if len(control.regions) != self._region_count:
            self._region_count = len(control.regions)
            logger.info("Bölge sayısı: %d" if self._region_count else "Bölge: tam ekran",
                        *([self._region_count] if self._region_count else []))

    def _draw_overlays(self, output, control, effect_dt, audio_state):
        if self.show_skeleton:
            for hand in self.hands:
                self.tracker.draw(output, hand)
        if self.recorder.update():
            logger.info("Kayıt bitti: %s", self.recorder.last_path)
        now = time.perf_counter()
        instant = 1.0 / max(now - self._previous, 1e-6)
        self._previous = now
        self.fps = instant if self.fps == 0.0 else 0.9 * self.fps + 0.1 * instant

        if self.show_hud:
            draw_regions(output, control.regions, control.selected_region_idx,
                         control.editing_region_id, control.moving_region_id,
                         not control.orb_mode, control.resizing_region_id)
            if not control.orb_mode and not control.lantern and not control.locked:
                draw_region_toolbar(output, control)
        self._draw_interaction_rings(output, control)
        if self.show_skeleton:
            self._draw_debug_overlays(output)
        if self.audio_on:
            self.audio_wave.update(effect_dt, audio_state)
        if self.show_hud:
            draw_hud(output, self.fps, control, self.vcam.active,
                     audio_hud_text(self.audio, self.audio_map) if self.audio_on else "")
            if self.audio_on:
                self.audio_wave.draw(output)
            notice = edit_notice(control) or self.machine.notice
            if notice:
                draw_notice(output, notice)
        if self.recorder.active:
            draw_rec(output, config.RECORD_SECONDS - self.recorder.elapsed)

    @staticmethod
    def _draw_interaction_rings(output, control):
        if control.hover_point:
            draw_hover(output, control.hover_point, control.hover_progress, control.hover_exit)
        if control.hold_point:
            draw_hold(output, control.hold_point, control.hold_progress, control.hold_label)
        if control.clear_point:
            draw_hold(output, control.clear_point, control.clear_progress, "CLEAR ALL", (60, 60, 255))
        if control.wheel_center is not None:
            draw_color_wheel(output, control)
        if control.framing_roi:
            draw_framing(output, control.framing_roi, control.framing_progress)
        if control.lantern_ring_point:
            draw_hold(output, control.lantern_ring_point, control.lantern_ring_progress, "LANTERN")
        if control.three_point:
            draw_hold(output, control.three_point, control.three_progress, "SWITCH MODE")

    def _draw_debug_overlays(self, output):
        for hand in self.hands:
            draw_pose_label(output, hand)
        if self.hands:
            draw_debug_block(output, self.hands[0])
        if self.audio_on:
            draw_audio_debug(output, self.audio)
        if self.orb.holder is not None:
            holder = next((h for h in self.hands if h.hand_id == self.orb.holder), None)
            if holder is not None:
                draw_orb_speed(output, holder, config.ORB_THROW_SPEED_THRESHOLD)

    def _show_preview(self, output, control):
        self.help_window.update(self.orb.enabled)
        preview = output
        if self.show_hud:  # kamera karesinin altına, dışına eklenir
            preview = append_shortcut_bar(output, shortcut_items(
                control, self.audio_on, self.vcam.active, self.recorder.active, self.show_skeleton,
                self.help_window.is_open, self.orb.particles.theme, self.plasma.enabled,
                self.paint.has_strokes))
        if self._window_shape != preview.shape:
            if self._window_shape is None:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.setMouseCallback(WINDOW, self.mouse)
                height, width = preview.shape[:2]
                fit_window(preview.shape, first_size(
                    PREVIEW_WIDTH, PREVIEW_WIDTH * height / width, max(width, PREVIEW_WIDTH))[0])
            else:
                fit_window(preview.shape)
            self._window_shape = preview.shape
        cv2.imshow(WINDOW, preview)

    def _handle_input(self, frame_size):
        self.mouse.configure(self.show_hud and not self.orb.enabled, frame_size)
        key_ex = cv2.waitKeyEx(1)
        shift = shift_pressed()
        preset_key, arrow = decode_preset_key(key_ex, shift), decode_arrow_key(key_ex, shift)
        key = 0xFF if preset_key or arrow else key_ex & 0xFF
        if preset_key:
            slot, saving = preset_key
            (self.save_slot if saving else self.load_slot)(slot, frame_size)
        if key in (ESC, ENTER) and self.machine.finish_move():
            key = 0xFF  # taşıma/boyutlandırma onaylandı; ESC uygulamayı kapatmasın
        if key == ESC:
            return False
        if arrow and not self.orb.enabled:
            self.machine.nudge_selected(*arrow, frame_size)
        self._commands.dispatch(key, self.orb.enabled)
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1

    def _step_frame(self):
        frame = self.reader.read()
        if frame is None:
            logger.warning("Camera frame could not be read.")
            return False
        self._ensure_vcam(frame)
        low_light = self._update_low_light(frame)
        person_mask = self.segmenter.process(frame)
        control = self._poll_hands(frame)
        audio_mod, audio_state = self._step_audio(control)

        effect_now = time.perf_counter()
        effect_dt, self._last_effect = effect_now - self._last_effect, effect_now
        output = render_scene(self.engine, self.orb, frame, control, self.hands, effect_dt,
                              person_mask, low_light, audio_mod, audio_state,
                              self.back_aura, self.plasma, self.paint)

        # Yayına iskelet, seçim çerçevesi ve HUD çizilmeden önceki temiz kare gider.
        if self.vcam.active:
            self.want_vcam = self.vcam.send(output)
        if self.headless and not self.want_vcam:
            self.headless = False
            logger.info("Normal önizleme moduyla devam ediliyor.")
        if self.headless:
            self._log_headless_state(control)
            return True

        self._draw_overlays(output, control, effect_dt, audio_state)
        self._show_preview(output, control)
        return self._handle_input((output.shape[1], output.shape[0]))

    def run(self):
        """Ana döngüyü çalıştırır ve çıkışta tüm kaynakları ExitStack ile güvenli biçimde kapatır."""
        def request_stop(*_):
            self.stop.set()
            signal.signal(signal.SIGINT, signal.default_int_handler)

        previous_handler = signal.signal(signal.SIGINT, request_stop)
        with contextlib.ExitStack() as stack:
            stack.callback(cv2.destroyAllWindows)
            stack.callback(self.segmenter.close)
            stack.callback(self.tracker.close)
            stack.callback(self.audio.stop)
            stack.callback(self.recorder.wait)
            stack.callback(self.recorder.stop)
            stack.callback(self.detection.close)
            stack.callback(self.camera.release)
            stack.callback(self.reader.close)  # okuma bitmeden kamera bırakılmaz
            stack.callback(self.vcam.close)
            stack.callback(signal.signal, signal.SIGINT, previous_handler)

            if self.args.preset:
                self.load_slot(self.args.preset, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            if self.args.audio:
                self.set_audio(True)  # presette ses kapalı olsa da
            while not self.stop.is_set():
                if not self._step_frame():
                    break


def main(argv=None):
    args = parse_args(argv)
    configure_logging(getattr(args, "log_level", "INFO"))
    size = cli.RESOLUTIONS.get(args.resolution)
    if size and size != (config.FRAME_WIDTH, config.FRAME_HEIGHT):
        # Sabitler içe aktarırken hesaplanır; yarım ölçeklenmiş bir uygulama açılmaz.
        raise SystemExit("--resolution yalnızca 'python main.py' ile çalışır; main() için önce "
                         "KAMERA_WIDTH ve KAMERA_HEIGHT ayarlanmalı.")
    config.CAMERA_INDEX, config.AUDIO_SOURCE = args.camera, args.audio_source
    config.VISION_BACKEND = args.vision_backend
    config.SEGMENTER_BACKEND = args.segmenter
    AppController(args).run()


if __name__ == "__main__":
    main()
