"""Kamera döngüsü. L: kilit, Tab/1-9: bölge seç, Z: seçili bölgeyi sil, R: tüm bölgeleri sil, V: sanal kamera, F: arka plan bulanıklığı, G: çift renkli kenar ışığı, E: kişi arkası ses katmanı, P: parçacık teması, Q: iki el arası plazma arkı, W: ışıkla çizim, H: durum kapsülünü ve alt kısayol şeridini gizle, D: el iskeleti, poz etiketi ve eşik göstergesi, K/?: ayrı yardım penceresi, B: landmark kaydı, ESC: çıkış."""

import argparse
import gc
import signal
import threading
import time

import cv2

import config
from detector import (AsyncPersonSegmenter, GestureStateMachine, HandTracker,
                      LatestFrameWorker, PersonSegmenter)
from recorder import LandmarkRecorder
from audio import AudioReactiveAnalyzer
from effects import (AudioLightMapper, AudioWaveVisualizer, BackAuraSystem,
                     ButterflyParticleSystem, LightOrbSystem, LightPaintSystem, PlasmaArcSystem,
                     theme_color)
# Bir kısmı burada kullanılmaz; main.draw_hud, main.px gibi erişimler için içe aktarılı tutulur.
from hud import (FONT, ORB_HINT, append_shortcut_bar, audio_hud_text, draw_audio_debug, draw_audio_meter,
                 draw_color_wheel, draw_debug_block, draw_framing, draw_help, draw_hold,
                 draw_hover, draw_hud, draw_notice, draw_orb_speed, draw_pose_label, draw_rec,
                 draw_region_toolbar, draw_regions, fit_text, help_lines, put_text, px,
                 render_help_window, shortcut_items, text_width)
from lighting import VirtualLightingEngine
from virtual_cam import VirtualCamera

# Kare döngüsü çok küçük geçici nesne üretir; sık gen0 çöp toplama p95 kare süresini sıçratır.
gc.set_threshold(30000, 20, 20)

WINDOW = "Virtual Lighting"
HELP_WINDOW = "Virtual Lighting - Help"
ESC = 27
TAB = 9
PREVIEW_WIDTH = 1280  # açılıştaki pencere genişliği; büyütülürse tam çözünürlük görünür


def open_camera():
    camera = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    # MJPG olmadan birçok webcam 720p'de düşük FPS verir.
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, 30)
    # Eski kareler kuyrukta birikmesin.
    if not camera.set(cv2.CAP_PROP_BUFFERSIZE, 1):
        print("Not: kamera sürücüsü tampon boyutu ayarını desteklemiyor.")
    if camera.isOpened():
        code = int(camera.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((code >> shift) & 0xFF) for shift in (0, 8, 16, 24))
        print(f"Kamera ayarı: {int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
              f"{fourcc if fourcc.isalnum() else '?'} "
              f"(istenen {config.FRAME_WIDTH}x{config.FRAME_HEIGHT} MJPG)")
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
        print(f"Kameradan gelen kare: {width}x{height} (büyütme yok)")
    elif width < config.FRAME_WIDTH or height < config.FRAME_HEIGHT:
        print(f"UYARI: kamera {width}x{height} veriyor; çıktı {config.FRAME_WIDTH}x"
              f"{config.FRAME_HEIGHT} boyutuna büyütülüyor (upscale). Bu gerçek detay eklemez.")
    else:
        print(f"Kameradan gelen kare: {width}x{height}; {config.FRAME_WIDTH}x"
              f"{config.FRAME_HEIGHT} boyutuna küçültülüyor")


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


def fit_window(shape, width=None):
    """Önizleme penceresini görüntünün en-boy oranına getirir (şerit açılıp kapanınca esnemesin)."""
    width = width or cv2.getWindowImageRect(WINDOW)[2]
    if width > 0:
        cv2.resizeWindow(WINDOW, width, round(width * shape[0] / shape[1]))


class HelpWindow:
    """K/? ile açılan, taşınıp boyutlandırılabilen ayrı yardım penceresi."""

    def __init__(self):
        self.is_open = False
        self._size = (520, 560)  # son boyut; yeniden açılınca korunur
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


def render_scene(engine, orb, butterflies, frame, control, hands, dt, person_mask=None,
                 low_light=0.0, audio_mod=None, audio_state=None, back_aura=None, plasma=None,
                 paint=None):
    """Efekt fiziğini ilerletir, kareyi aydınlatır ve efektleri çizer; temiz (HUD'suz) kareyi döndürür.

    Katman sırası: aydınlatılmış arka plan, kişi arkası katman, kişi, kelebekler, plazma arkı, ışıkla çizim ve top.
    Top ve ark önce güncellenir: çevre ışığı ve kaynağı aynı karede aynı konumdadır.
    """
    butterflies.update(dt, control)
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
    butterflies.draw(output)
    if plasma is not None:
        plasma.draw(output)
    if paint is not None:
        paint.update(dt, control, hands, audio_state)
        paint.draw(output)
    orb.draw(output, audio_state)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="El hareketiyle sanal ortam isigi")
    parser.add_argument("--virtual-cam", action="store_true",
                        help="acilista sanal kamera yayinini baslat")
    parser.add_argument("--orb", action="store_true",
                        help="Isik Paslasma modu acik basla (T tusu ile de acilir)")
    parser.add_argument("--headless", action="store_true",
                        help="onizleme penceresi acma (sanal kamera otomatik acilir)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    headless = args.headless
    want_vcam = args.virtual_cam or headless or config.VIRTUAL_CAM_ENABLED

    camera = open_camera()
    if not camera.isOpened():
        camera.release()
        raise SystemExit(f"Camera {config.CAMERA_INDEX} could not be opened.")

    # Ctrl+C döngüyü kare sınırında durdurur; ikinci Ctrl+C zorla keser.
    stop = threading.Event()

    def request_stop(*_):
        stop.set()
        signal.signal(signal.SIGINT, signal.default_int_handler)

    previous_handler = signal.signal(signal.SIGINT, request_stop)

    tracker = HandTracker()
    segmenter = AsyncPersonSegmenter() if config.SEGMENTATION_ASYNC else PersonSegmenter()
    recorder = LandmarkRecorder()
    tracker.recorder = recorder
    help_window = HelpWindow()
    audio = AudioReactiveAnalyzer()
    audio_map = AudioLightMapper()
    audio_wave = AudioWaveVisualizer()
    audio_on = False
    audio_dt_mark = time.perf_counter()
    engine = VirtualLightingEngine()
    machine = GestureStateMachine()
    vcam = VirtualCamera()
    detection = LatestFrameWorker(tracker.process)
    hands = []
    show_skeleton = True
    show_hud = True
    fps = 0.0
    was_locked = None
    region_count = 0
    window_shape = None  # pencerenin ayarlandığı görüntü boyutu; None: pencere yok
    reader = FrameReader(camera)
    meter = LowLightMeter()
    butterflies = ButterflyParticleSystem()
    orb = LightOrbSystem()
    back_aura = BackAuraSystem()
    plasma = PlasmaArcSystem()
    paint = LightPaintSystem()
    low_light_on = False
    set_orb_mode(orb, tracker, machine, args.orb)
    previous = last_effect = time.perf_counter()

    try:
        while not stop.is_set():
            frame = reader.read()
            if frame is None:
                print("Camera frame could not be read.")
                break

            # Yayın, çıktı boyutuyla açılır.
            if want_vcam and not vcam.active:
                want_vcam = vcam.start(frame.shape[1], frame.shape[0])
                if want_vcam and headless:
                    print("Arka planda çalışıyor. Çıkmak için Ctrl+C.")

            # El algılama ayrı iş parçacığındadır ve beklenmez: her karede en son
            # hazır sonuç kullanılır.
            low_light = meter.update(frame)
            tracker.low_light_factor = low_light
            if (low_light > config.LOW_LIGHT_ON) != low_light_on and (
                low_light > config.LOW_LIGHT_ON or low_light < config.LOW_LIGHT_OFF
            ):
                low_light_on = low_light > config.LOW_LIGHT_ON
                print(f"Düşük ışık modu: {'AÇIK' if low_light_on else 'KAPALI'} "
                      f"(parlaklık {meter.mean_luma:.0f})")
            detection.submit(frame)
            person_mask = segmenter.process(frame)
            control = machine.state
            latest = detection.poll()
            if latest is not None:
                hands = latest
                control = machine.update(hands, (frame.shape[1], frame.shape[0]))
                if control.mode_switch:  # 3 parmak: LIGHTING <-> ORB_PASS
                    control.mode_switch = False
                    set_orb_mode(orb, tracker, machine, not orb.enabled)
                    print(f"Mod: {'ORB PASS' if orb.enabled else 'LIGHTING'} (3 parmak)")
                    control = machine.state
            if control.lantern or engine.lantern_level > 0.0:
                control.lantern_color = theme_color(control) or (235, 245, 255)
            audio_mod = audio_state = None
            if audio_on:
                # Kilitsiz okuma: ses iş parçacığı beklenmez.
                audio_state = audio.get_state()
                audio_now = time.perf_counter()
                audio_step = audio_now - audio_dt_mark
                audio_mod = audio_map.update(audio_state, len(control.regions), audio_step)
                audio_dt_mark = audio_now
                orb.set_audio(audio_state, audio_step, audio_map.style_name == "BEAT")
            else:
                orb.set_audio(None, 0.0)
            # Kelebekler ve ışık topu hem önizlemede hem yayında görünür.
            effect_now = time.perf_counter()
            effect_dt, last_effect = effect_now - last_effect, effect_now
            output = render_scene(engine, orb, butterflies, frame, control, hands, effect_dt,
                                  person_mask, low_light, audio_mod, audio_state, back_aura, plasma, paint)

            # Yayına iskelet, seçim çerçevesi ve HUD çizilmeden önceki temiz kare gider.
            if vcam.active:
                want_vcam = vcam.send(output)

            if headless and not want_vcam:
                headless = False
                print("Normal önizleme moduyla devam ediliyor.")
            if headless:
                # Ekranda HUD olmadığı için kilit durumu terminale yazılır.
                if control.locked != was_locked:
                    was_locked = control.locked
                    print("Kilit: LOCKED" if was_locked else "Kilit: ACTIVE")
                if len(control.regions) != region_count:
                    region_count = len(control.regions)
                    print(f"Bölge sayısı: {region_count}" if region_count else "Bölge: tam ekran")
                continue

            if show_skeleton:
                for hand in hands:
                    tracker.draw(output, hand)

            if recorder.update():
                print(f"Kayıt bitti: {recorder.last_path}")
            now = time.perf_counter()
            instant = 1.0 / max(now - previous, 1e-6)
            previous = now
            fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant

            if show_hud:
                draw_regions(output, control.regions, control.selected_region_idx,
                             control.editing_region_id)
                if not control.orb_mode and not control.lantern and not control.locked:
                    draw_region_toolbar(output, control)
            if control.hover_point:
                draw_hover(output, control.hover_point, control.hover_progress, control.hover_exit)
            if control.hold_point:
                draw_hold(output, control.hold_point, control.hold_progress, control.hold_label)
            if control.clear_point:
                draw_hold(output, control.clear_point, control.clear_progress, "CLEAR ALL",
                          (60, 60, 255))
            if control.wheel_center is not None:
                draw_color_wheel(output, control)
            if control.framing_roi:
                draw_framing(output, control.framing_roi, control.framing_progress)
            if control.lantern_ring_point:
                draw_hold(output, control.lantern_ring_point, control.lantern_ring_progress, "LANTERN")
            if control.three_point:
                draw_hold(output, control.three_point, control.three_progress, "SWITCH MODE")
            # Etiketler tekerlekten sonra çizilir, yoksa bitişik elinki altında kalır.
            if show_skeleton:
                for hand in hands:
                    draw_pose_label(output, hand)
            if show_skeleton and hands:
                draw_debug_block(output, hands[0])
            if show_skeleton and audio_on:
                draw_audio_debug(output, audio)
            if show_skeleton and orb.holder is not None:
                holder = next((h for h in hands if h.hand_id == orb.holder), None)
                if holder is not None:
                    draw_orb_speed(output, holder, config.ORB_THROW_SPEED_THRESHOLD)
            if audio_on:
                audio_wave.update(effect_dt, audio_state)
            if show_hud:
                draw_hud(output, fps, control, vcam.active,
                         audio_hud_text(audio, audio_map) if audio_on else "")
                if audio_on:
                    audio_wave.draw(output)  # H ile HUD gizlenince dalga da gizlenir
                if machine.notice:
                    draw_notice(output, machine.notice)
            if recorder.active:
                draw_rec(output, config.RECORD_SECONDS - recorder.elapsed)
            help_window.update(orb.enabled)
            preview = output
            if show_hud:  # kamera karesinin altına, dışına eklenir
                preview = append_shortcut_bar(output, shortcut_items(
                    control, audio_on, vcam.active, recorder.active, show_skeleton,
                    help_window.is_open, butterflies.theme, plasma.enabled,
                    paint.has_strokes))
            if window_shape != preview.shape:
                if window_shape is None:
                    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                    fit_window(preview.shape, PREVIEW_WIDTH)
                else:
                    fit_window(preview.shape)
                window_shape = preview.shape
            cv2.imshow(WINDOW, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ESC:
                break
            if key in (ord("d"), ord("D")):
                show_skeleton = not show_skeleton
            if key in (ord("h"), ord("H")):
                show_hud = not show_hud
            if key in (ord("k"), ord("K"), ord("?")):
                help_window.toggle(orb.enabled)
            if key in (ord("e"), ord("E")):
                print(f"Kisi arkasi katman: {machine.state.cycle_back_aura()}")
            if key in (ord("q"), ord("Q")):
                print(f"Plazma arki: {'ACIK' if plasma.toggle() else 'KAPALI'}")
            if key in (ord("f"), ord("F")):
                print(f"Arka plan bulanikligi: {machine.state.cycle_bokeh()}")
            if key in (ord("g"), ord("G")):
                machine.state.split_rim = not machine.state.split_rim
                print(f"Cift renkli kenar isigi: {'ACIK' if machine.state.split_rim else 'KAPALI'}")
            if key in (ord("m"), ord("M")):
                audio_on = not audio_on
                if audio_on:
                    audio.start()
                    audio_dt_mark = time.perf_counter()
                else:
                    audio.stop()
                print(f"Ses tepkili isik: {'ACIK' if audio_on else 'KAPALI'}")
            if key in (ord("s"), ord("S")) and audio_on:
                print(f"Ses kaynagi: {audio.toggle_source()}")
                audio_dt_mark = time.perf_counter()
            if key in (ord("a"), ord("A")) and audio_on:
                print(f"Ses stili: {audio_map.cycle_style()}")
            if key in (ord("b"), ord("B")):
                if recorder.active:
                    print(f"Kayıt durduruldu: {recorder.stop()}")
                else:
                    recorder.start()
                    print(f"Kayıt başladı ({config.RECORD_SECONDS:.0f} sn)")
            if key in (ord("t"), ord("T")):
                set_orb_mode(orb, tracker, machine, not orb.enabled)
                print(f"Mod: {'ORB PASS' if orb.enabled else 'LIGHTING'}")
            elif orb.enabled:
                # ORB_PASS: yalnızca top tuşları; aydınlatma tuşları (L kilit, Z, R, TAB, 1-9) yok sayılır.
                if key in (ord("c"), ord("C")):
                    orb.cycle_color()
                elif key in (ord("x"), ord("X")):
                    orb.clear()
                    plasma.close()
                elif key in (ord("l"), ord("L")):
                    orb.toggle_grip()
            else:
                if key in (ord("n"), ord("N")):
                    machine.cycle_mode()
                if key in (ord("+"), ord("=")):
                    machine.adjust_dimmer(0.10)
                if key in (ord("-"), ord("_")):
                    machine.adjust_dimmer(-0.10)
                if key in (ord("p"), ord("P")):
                    machine.notify(f"PARTICLES: {butterflies.cycle_theme()}")
                if key in (ord("w"), ord("W")):
                    print(f"Isikla cizim: {machine.state.cycle_paint()}")
                if key in (ord("x"), ord("X")) and machine.state.painting:
                    paint.clear()
                if key in (ord("o"), ord("O")):
                    machine.toggle_lights()
                if key in (ord("l"), ord("L")):
                    machine.toggle_lock()
                if key == TAB:
                    machine.cycle_region()
                if ord("1") <= key <= ord("9"):
                    machine.select_region(key - ord("0"))
                if key in (ord("z"), ord("Z")):
                    machine.delete_region()
                if key in (ord("r"), ord("R")):
                    machine.clear_rois()
                if key in (ord("u"), ord("U")):
                    if machine.state.painting and paint.undo_stroke():
                        machine.notify("UNDO STROKE")
                    else:
                        machine.undo()
            if key in (ord("v"), ord("V")):
                want_vcam = not vcam.active  # açma bir sonraki karede yapılır
                if not want_vcam:
                    vcam.close()
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        vcam.close()
        reader.close()  # okuma bitmeden kamera bırakılmaz
        camera.release()
        detection.close()
        recorder.stop()
        recorder.wait()
        audio.stop()
        tracker.close()
        segmenter.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
