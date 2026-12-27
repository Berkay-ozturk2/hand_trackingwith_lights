"""Debounce, cooldown, geri alma yığını ve HSM mod geçişlerini yöneten hareket durum makinesi."""

import time
from collections import Counter, deque
from dataclasses import replace

import numpy as np

import config
from gestures import geometry
from gestures.classify import (
    INDEX_TIP,
    MIDDLE_MCP,
    OPEN_POSES,
    WRIST,
    Gesture,
    combine,
    pinch_to_dimmer,
    two_hand_radius,
)
from gestures.modes import (
    LanternMode,
    LightingMode,
    LockedMode,
    OrbPassMode,
    RegionTransformMode,
)
from gestures.region_editor import RegionEditorMixin
from gestures.state import ControlState


class GestureStateMachine(RegionEditorMixin):
    """Debounce ve cooldown uygulayan hareket durum makinesi.

    Kadrajdaki eller önce tek bir harekete indirgenir (combine). Yumruk, zafer ve
    Shaka her tutuşta bir kez tetiklenir; yeniden tetiklemek için hareketi bırakmak
    gerekir. Kilitliyken yalnızca Shaka işlenir.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._candidate = Gesture.NONE
        self._count = 0
        self._run_since = clock()  # son ham hareketin başladığı an
        self._samples = deque()  # (zaman, ham hareket): kayan pencere
        self._fired = False
        self._last_trigger = float("-inf")
        self._last_lock_trigger = float("-inf")
        self._last_hand = clock()
        self._last_pair = float("-inf")  # iki elin birlikte görüldüğü son an
        self._roi_done = False  # bu kıskaçta iş bitti, bırakılmadan yenisi başlamaz
        self.state = ControlState()
        self._modes = {
            "transform": RegionTransformMode(),
            "orb": OrbPassMode(),
            "lantern": LanternMode(),
            "locked": LockedMode(),
            "lighting": LightingMode(),
        }
        self._stop_framing()
        self._stop_wheel()
        self._stop_hover()
        self._stop_toolbar()
        self._last_widget = float("-inf")
        self._pickup = None  # seçim anındaki parmak arası; değişene kadar dimmer beklemede
        self._holds = {
            Gesture.OK_SIGN: (config.OK_SIGN_HOLD_SECONDS, "DELETE REGION", self.delete_region),
            Gesture.VICTORY_PAIR: (config.VICTORY_PAIR_HOLD_SECONDS, "SYNC REGIONS", self._sync_regions),
        }
        self._stop_hold()
        self._ratios = deque()  # (zaman, başparmak-işaret oranı); dimmer kilidi için
        self._dimmer_open = False
        self._fist_since = None  # yumruğun başladığı an (El Feneri)
        self._fist_seen = 0.0
        self._lantern_lost = None  # fenerde elin kaybolduğu an
        self._lantern_open = None  # fenerde elin açık kaldığı an
        self._three_since = None
        self._three_seen = 0.0
        self._last_switch = float("-inf")
        self._undo = []
        self._undo_tag = None
        self._undo_touch = float("-inf")
        self._notice = ""
        self._notice_until = float("-inf")
        self._victory_since = None
        self._shaka_two_since = None
        self._edit_saved = False  # süren taşıma/boyutlandırma undo yığınına yazıldı mı
        self._drag = None
        self._wheel_box = None
        self._move_grab = None
        self._move_value = None
        self._move_still = None
        self._move_armed = False
        self._move_fist = self._move_lost = None
        self._move_raw = Gesture.NONE
        self._move_release = None  # onaylayan poz; bırakılana kadar yok sayılır

    # ---- Bildirim ve Geri Alma (Undo) ----

    @property
    def notice(self):
        """Kısa süreli HUD bildirimi (ör. UNDO); süresi dolduysa boş yazı."""
        return self._notice if self._clock() < self._notice_until else ""

    def notify(self, text):
        """Kısa süreli HUD bildirimi gösterir (yalnızca ASCII)."""
        self._notice = text
        self._notice_until = self._clock() + config.NOTICE_SECONDS

    def _push_undo(self, tag=None, extra=None, on_undo=None):
        """Değişiklikten ÖNCE çağrılır. Aynı etiketli sürekli ayar tek adım sayılır."""
        now = self._clock()
        if tag is not None and tag == self._undo_tag and now - self._undo_touch < config.UNDO_COALESCE_SECONDS:
            self._undo_touch = now
            return
        state = self.state
        self._undo.append({
            "regions": [replace(r) for r in state.regions],
            "selected": state.selected_region_idx,
            "editing": state.editing_region_id,
            "mode_index": state.mode_index,
            "custom_rgb": state.custom_rgb,
            "dimmer": state.dimmer,
            "extra": {name: getattr(state, name) for name in extra or ()},
            "on_undo": on_undo,
        })
        del self._undo[:-config.UNDO_LIMIT]
        self._undo_tag, self._undo_touch = tag, now

    def undo(self):
        """Son değişikliği geri alır (bölgeler, seçim, mod, renk, parlaklık). True: bir şey geri alındı."""
        state = self.state
        unused = state.held_region_id is not None and not self._edit_saved
        self.finish_move()
        self.end_drag()
        self._notice_until = self._clock() + config.NOTICE_SECONDS
        if unused:
            self._notice = "EDIT CANCELLED"
            return True
        if not self._undo:
            self._notice = "NOTHING TO UNDO"
            return False
        snap = self._undo.pop()
        state.regions = snap["regions"]
        state.selected_region_idx = snap["selected"]
        state.editing_region_id = snap["editing"]
        state.mode_index = snap["mode_index"]
        state.custom_rgb = snap["custom_rgb"]
        state.dimmer = snap["dimmer"]
        for name, value in snap["extra"].items():
            setattr(state, name, value)
        if snap["on_undo"]:
            snap["on_undo"]()
        state.wheel_pick = None
        self._pickup = None
        self._undo_tag = None
        self._stop_framing()
        self._stop_hover()
        self._stop_toolbar()
        self._notice = "UNDO"
        return True

    def load_scene(self, values, regions, tag=None, on_undo=None):
        """Sahnenin tamamını tek undo adımıyla değiştirir (preset yükleme); kilitliyken de çalışır."""
        self.finish_move()
        self.end_drag()
        self._push_undo(tag, values, on_undo)
        state = self.state
        for name, value in values.items():
            setattr(state, name, value)
        state.regions = regions
        state.selected_region_idx = len(regions) - 1 if regions else None
        state.editing_region_id = None
        state.wheel_pick = None
        self._pickup = None
        self._reset_dimmer_lock()
        self._stop_framing()
        self._stop_wheel()
        self._stop_hover()
        self._stop_toolbar()

    # ---- Geçici Etkileşim Temizliği (Tek Merkez) ----

    def _clear_transient(self, *, include_lantern=False, include_three=False, reset_debounce=False):
        """Mod geçişlerinde tüm geçici el etkileşimlerini tek yerden temizler."""
        self._stop_spot()
        self._stop_framing()
        self._stop_wheel()
        self._stop_hover()
        self._stop_toolbar()
        self._stop_hold()
        self._reset_dimmer_lock()
        if include_lantern:
            self._stop_lantern(disperse=False)
        if include_three:
            self._stop_three()
        if reset_debounce:
            self._reset_debounce()

    def _stop_spot(self):
        self.state.spot_active = False
        self.state.spot_center = None
        self.state.spot_radius = None

    def _stop_framing(self):
        self.state.framing_roi = None
        self.state.framing_progress = 0.0
        self._anchor = None
        self._anchor_since = 0.0
        self._smooth_rect = None
        self._close_since = None
        self.state.clear_point = None
        self.state.clear_progress = 0.0

    def _stop_wheel(self):
        self.state.wheel_center = None
        self._smooth_tip = None

    def _stop_hold(self):
        self.state.hold_point = None
        self.state.hold_progress = 0.0
        self.state.hold_label = ""
        self._hold_gesture = None
        self._hold_since = 0.0
        self._hold_done = False

    def _stop_toolbar(self):
        state = self.state
        state.toolbar_rects = ()
        state.toolbar_hover = None
        state.toolbar_progress = 0.0
        state.toolbar_fired = None
        self._tb_button = None
        self._tb_since = 0.0
        self._tb_miss = None
        self._tb_done = False

    def _stop_hover(self):
        self.state.hover_point = None
        self.state.hover_progress = 0.0
        self.state.hover_exit = False
        self._hover_region = None
        self._hover_anchor = None
        self._hover_since = 0.0
        self._hover_done = False

    def _stop_three(self):
        self._three_since = None
        self.state.three_point = None
        self.state.three_progress = 0.0

    def _stop_lantern(self, disperse):
        """Feneri bitirir; disperse=True ışığın odaya dağılmasını, False sessiz solmayı ister."""
        state = self.state
        if state.lantern:
            state.lantern_disperse = disperse
        state.lantern = False
        self._fist_since = None
        self._lantern_lost = self._lantern_open = None
        state.lantern_ring_point = None
        state.lantern_ring_progress = 0.0

    # ---- Mod & Işık Komutları ----

    def set_orb_mode(self, enabled):
        """LIGHTING <-> ORB_PASS. ORB_PASS'te tüm aydınlatma hareketleri yok sayılır."""
        self.finish_move()
        self.end_drag()
        self._move_release = None
        state = self.state
        state.orb_mode = enabled
        if not enabled:
            state.orb_status = ""
        self._clear_transient(include_lantern=True, include_three=True, reset_debounce=True)
        state.gesture = Gesture.NONE
        self._last_switch = self._clock()
        self._roi_done = False
        self._fired = True
        self._last_hand = self._clock()

    def toggle_lights(self):
        """O tuşu: tüm ışıkları kapatır/açar."""
        self.state.lights_off = not self.state.lights_off

    def cycle_mode(self):
        """N tuşu ve ZAFER: seçili bölgeyi, yoksa sahneyi sıradaki hazır moda geçirir."""
        state = self.state
        if state.lights_off:
            return
        self._push_undo()
        region = state.selected
        if region:
            index = (config.MODES.index(region.mode) + 1) % len(config.MODES)
            region.mode, region.custom_rgb = config.MODES[index], None
        else:
            state.mode_index = (state.mode_index + 1) % len(config.MODES)
            state.custom_rgb = None
        state.wheel_pick = None

    def adjust_dimmer(self, delta):
        """+/- tuşları: seçili bölgenin, yoksa sahnenin parlaklığını delta kadar değiştirir."""
        state = self.state
        if state.lights_off:
            return
        region = state.selected
        current = region.brightness if region else state.dimmer
        level = min(max(round(current + delta, 2), config.DIMMER_MIN), 1.0)
        if level == current:
            return
        self._push_undo("dim")
        if region:
            region.brightness = level
        else:
            state.dimmer = level

    def toggle_lock(self):
        self._set_locked(not self.state.locked)

    def _set_locked(self, locked):
        self.finish_move()
        self.state.locked = locked
        self._fired = True
        self._last_hand = self._clock()
        if locked:
            self._clear_transient()

    # ---- Ana Kare Güncelleme Döngüsü (HSM Dağıtıcı) ----

    def update(self, hands, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT)):
        """El listesini aktif etkileşim moduna yönlendirir. frame_size: (genişlik, yükseklik)."""
        now = self._clock()
        state = self.state
        if state.held_region_id is not None:
            return self._modes["transform"].update(self, hands, now, frame_size)
        if self._move_release is not None and (
                not hands or combine(hands) not in (self._move_release, Gesture.NONE)):
            self._move_release = None
        if self._move_release is None:
            self._update_mode_switch(hands, now)
        if state.orb_mode:
            return self._modes["orb"].update(self, hands, now, frame_size)
        if not state.locked and self._move_release is None and self._update_lantern(hands, now):
            return self._modes["lantern"].update(self, hands, now, frame_size)
        if state.locked:
            self._stop_lantern(disperse=False)

        self._ingest_gesture(hands, now)
        self._update_lock_and_idle(hands, now)
        mode_key = "locked" if state.locked else "lighting"
        return self._modes[mode_key].update(self, hands, now, frame_size)

    def _ingest_gesture(self, hands, now):
        """Ham hareketi birleştirir, iki-el geçiş korumasını ve debounce filtresini uygular."""
        state = self.state
        raw = combine(hands, state.gesture is Gesture.COLOR_WHEEL)
        if len(hands) >= 2:
            self._last_pair = now
        elif now - self._last_pair < config.TWO_HAND_RELEASE_COOLDOWN and raw is not Gesture.SHAKA:
            raw = Gesture.NONE
        if self._move_release is not None:
            raw = Gesture.NONE
        if state.painting and raw in (Gesture.DIMMER, Gesture.COLOR_WHEEL):
            raw = Gesture.NONE
        if raw is Gesture.PINCH_PAIR or (len(hands) >= 2 and any(h.is_pinching for h in hands)):
            self._stop_hold()
            self._stop_hover()
            self._stop_toolbar_dwell()
            self._reset_dimmer_lock()
        self._debounce(raw)

    def _update_lock_and_idle(self, hands, now):
        """Otomatik kilit zamanlayıcısı ve Shaka kilit/açma tetikleyicisi."""
        state = self.state
        if hands:
            self._last_hand = now
        elif not state.locked and now - self._last_hand >= config.AUTO_LOCK_SECONDS:
            self._set_locked(True)

        gesture = state.gesture
        if gesture is Gesture.SHAKA and len(hands) >= 2:
            self._shaka_two_since = self._shaka_two_since or now
        else:
            self._shaka_two_since = None
        if gesture is Gesture.SHAKA:
            steady = (self._shaka_two_since is None
                      or now - self._shaka_two_since >= config.SHAKA_TWO_HAND_HOLD_SECONDS)
            if steady and not self._fired and now - self._last_lock_trigger >= config.LOCK_COOLDOWN:
                self._set_locked(not state.locked)
                self._last_lock_trigger = now

    # ---- THREE Mod Geçişi ve El Feneri ----

    def _update_mode_switch(self, hands, now):
        """THREE yavaşça (hız < MODE_SWITCH_MAX_SPEED) 0.75 sn tutulursa mode_switch istenir."""
        state = self.state
        hand = None
        if (state.orb_mode or not state.locked) and now - self._last_switch >= config.MODE_SWITCH_COOLDOWN:
            hand = next(
                (h for h in hands
                 if h.pose is Gesture.THREE and np.hypot(*h.velocity) < config.MODE_SWITCH_MAX_SPEED),
                None,
            )
        if hand is None:
            if self._three_since is not None and now - self._three_seen > config.MODE_SWITCH_GRACE:
                self._stop_three()
            return
        if self._three_since is None:
            self._three_since = now
        self._three_seen = now
        cx, _ = hand.center
        top = float(hand.points[:, 1].min())
        state.three_point = (cx, max(top - config.UI_SCALE * 50, config.UI_SCALE * 40))
        state.three_progress = min((now - self._three_since) / config.MODE_SWITCH_THREE_HOLD_SECONDS, 1.0)
        if state.three_progress >= 1.0:
            state.mode_switch = True
            self._last_switch = now
            self._stop_three()

    def _track_active_lantern(self, hands, now):
        state = self.state
        point = state.lantern_point
        hand = None
        if point is not None and hands:
            best = min(hands, key=lambda h: np.hypot(h.center[0] - point[0], h.center[1] - point[1]))
            if np.hypot(best.center[0] - point[0], best.center[1] - point[1]) <= config.LANTERN_TRACK_GATE:
                hand = best
        if hand is None:
            self._lantern_open = None
            self._lantern_lost = self._lantern_lost or now
            if now - self._lantern_lost >= config.LANTERN_LOST_SECONDS:
                self._stop_lantern(disperse=False)
                return False
            return True
        self._lantern_lost = None
        state.lantern_point = hand.center
        if hand.pose in OPEN_POSES:
            self._lantern_open = self._lantern_open or now
            if now - self._lantern_open >= config.LANTERN_OPEN_HOLD:
                self._stop_lantern(disperse=True)
                return False
        else:
            self._lantern_open = None
        return True

    def _update_lantern(self, hands, now):
        """LIGHTING: 2 sn kararlı yumruk El Feneri'ni açar; avuç açılınca ya da el kaybolunca kapanır."""
        state = self.state
        if state.lantern:
            return self._track_active_lantern(hands, now)

        fist = next((h for h in hands if h.pose is Gesture.FIST), None)
        if fist is None:
            if self._fist_since is not None and now - self._fist_seen > config.MODE_SWITCH_GRACE:
                self._stop_lantern(disperse=False)
            return False
        self._fist_since = self._fist_since or now
        self._fist_seen = now
        held = now - self._fist_since
        if held >= config.LANTERN_FIST_HOLD_SECONDS:
            self._stop_lantern(disperse=False)
            state.lantern, state.lantern_disperse = True, False
            state.lantern_point = fist.center
            self._clear_transient(reset_debounce=True)
            state.gesture = Gesture.NONE
            return True
        if held >= config.LANTERN_RING_START:
            state.lantern_ring_point = fist.center
            state.lantern_ring_progress = (
                (held - config.LANTERN_RING_START)
                / (config.LANTERN_FIST_HOLD_SECONDS - config.LANTERN_RING_START)
            )
        return False

    # ---- Tutarak Tetiklenen Komutlar, Zafer, Dimmer, Tekerlek, Spot, ROI ----

    def _sync_regions(self):
        """Seçili bölgenin renk ve ışık modunu tüm bölgelere yayar; bölge yoksa sonraki tema."""
        state = self.state
        if state.lights_off:
            return
        self._push_undo()
        if state.regions:
            source = state.selected
            mode = source.mode if source else config.MODES[state.mode_index]
            custom = source.custom_rgb if source else state.custom_rgb
            for region in state.regions:
                region.mode, region.custom_rgb = mode, custom
        else:
            state.mode_index = (state.mode_index + 1) % len(config.MODES)
            state.custom_rgb = None
        state.wheel_pick = None

    def _update_hold(self, gesture, hands):
        """OK ve çift zafer gibi komutlar hareket yeterince tutulunca bir kez çalışır."""
        state = self.state
        spec = self._holds.get(gesture)
        if gesture is Gesture.OK_SIGN and (
                len(hands) != 1 or self._clock() - self._last_pair < config.OK_SIGN_PAIR_GUARD):
            self._stop_hold()
            return
        if spec is None or (self._candidate is not gesture and self._diverged()):
            self._stop_hold()
            return
        if self._candidate is not gesture or not hands:
            return
        seconds, label, action = spec
        now = self._clock()
        if self._hold_gesture is not gesture:
            self._hold_gesture, self._hold_since, self._hold_done = gesture, now, False
        if self._hold_done:
            return
        held = now - self._hold_since
        if gesture is Gesture.OK_SIGN:
            held -= config.OK_SIGN_ENTRY_SECONDS
            if held < 0.0:
                return
        if held >= seconds:
            action()
            self._hold_done = True
            state.hold_point, state.hold_progress, state.hold_label = None, 0.0, ""
            return
        centers = np.mean([hand.palm_center for hand in hands[:2]], axis=0)
        state.hold_point = (float(centers[0]), float(centers[1]))
        state.hold_progress = held / seconds
        state.hold_label = label

    def _update_victory(self, gesture, hands, current, now):
        """Tek el ZAFER mod değiştirmeden önce VICTORY_HOLD_SECONDS sabit durmalı."""
        valid = (gesture is Gesture.VICTORY and len(hands) == 1
                 and now - self._last_pair >= config.OK_SIGN_PAIR_GUARD)
        if not valid or (not current and self._diverged()):
            self._victory_since = None
            return
        if not current:
            return
        if self._victory_since is None:
            self._victory_since = now
        if now - self._victory_since >= config.VICTORY_HOLD_SECONDS:
            self._trigger(gesture)

    def _dimmer_unlocked(self, ratio):
        """Dimmer yalnızca belirgin bir açma/kapama hareketinden sonra çalışır."""
        now = self._clock()
        history = self._ratios
        history.append((now, ratio))
        window = max(config.DIMMER_IDLE_SECONDS, config.DIMMER_ENGAGE_WINDOW)
        while history and now - history[0][0] > window:
            history.popleft()
        recent = [r for t, r in history if now - t <= config.DIMMER_ENGAGE_WINDOW]
        if max(recent) - min(recent) >= config.DIMMER_ENGAGE_DELTA:
            self._dimmer_open = True
        elif self._dimmer_open and now - history[0][0] >= config.DIMMER_IDLE_SECONDS * 0.95:
            values = [r for _, r in history]
            if max(values) - min(values) < config.DIMMER_IDLE_DELTA:
                self._dimmer_open = False
        return self._dimmer_open

    def _reset_dimmer_lock(self):
        self._ratios.clear()
        self._dimmer_open = False

    def _dim(self, pinch_ratio):
        if self._pickup is not None:
            if abs(pinch_ratio - self._pickup) < config.DIMMER_PICKUP:
                return
            self._pickup = None
        self._push_undo("dim")
        target = self.state.selected
        if target:
            target.brightness = pinch_to_dimmer(pinch_ratio)
        else:
            self.state.dimmer = pinch_to_dimmer(pinch_ratio)

    def _update_spot(self, gesture, hands):
        state = self.state
        opened = [h for h in hands if h.pose in OPEN_POSES]
        if gesture is Gesture.OPEN_PAIR:
            state.spot_active = True
            if len(opened) >= 2:
                first, second = opened[:2]
                state.spot_center = tuple(
                    (a + b) / 2 for a, b in zip(first.palm_center, second.palm_center)
                )
                state.spot_radius = two_hand_radius(first, second)
        elif gesture is Gesture.OPEN:
            state.spot_active = True
            hand = opened[0] if opened else (hands[0] if hands else None)
            state.spot_center = hand.palm_center if hand else None
            state.spot_radius = None
        else:
            self._stop_spot()

    def _update_wheel(self, hands, frame_size):
        """Bitişik elin avucunda tekerlek; diğer elin işaret ucu renk seçer."""
        state = self.state
        pointer = next((h for h in hands if h.pose is Gesture.DIMMER), None)
        if pointer is None:
            return
        palm = next(h for h in hands if h is not pointer)
        tip = pointer.points[INDEX_TIP]
        if self._smooth_tip is not None:
            tip = self._smooth_tip + config.EMA_POINTER * (tip - self._smooth_tip)
        self._smooth_tip = tip

        radius = config.WHEEL_RADIUS
        target = (palm.points[WRIST] + palm.points[MIDDLE_MCP]) / 2
        target = np.clip(target, radius, np.subtract(frame_size, radius + 1))
        center = state.wheel_center
        if center is None:
            center = target
        elif np.linalg.norm(np.subtract(tip, center)) > radius:
            center = np.add(center, config.EMA_POINTER * np.subtract(target, center))
        state.wheel_center = tuple(float(v) for v in center)

        dx, dy = (float(v) for v in np.subtract(tip, state.wheel_center))
        rgb = geometry.pick_wheel_color(dx, dy)
        if rgb:
            self._push_undo("wheel")
            (state.selected or state).custom_rgb = rgb
            state.wheel_pick = (dx, dy)

    def _select_roi(self, hands, frame_size, now):
        state = self.state
        if self._roi_done:
            return
        width, height = frame_size
        points = np.array([hand.pinch_point for hand in hands], np.float32)
        if np.linalg.norm(points[0] - points[1]) < config.ROI_MIN_SIZE_RATIO * width:
            since = now if self._close_since is None else self._close_since
            self._stop_framing()
            self._close_since = since
            held = now - since
            if held >= config.CLEAR_ALL_HOLD_SECONDS:
                self.clear_rois()
                self._roi_done = True
            elif held >= config.CLEAR_ALL_GRACE_SECONDS and state.regions:
                state.clear_point = tuple(float(v) for v in points.mean(axis=0))
                state.clear_progress = (
                    (held - config.CLEAR_ALL_GRACE_SECONDS)
                    / (config.CLEAR_ALL_HOLD_SECONDS - config.CLEAR_ALL_GRACE_SECONDS)
                )
            return
        self._close_since = None
        state.clear_point, state.clear_progress = None, 0.0

        points = np.clip(points, 0, (width - 1, height - 1))
        corners = np.concatenate((points.min(axis=0), points.max(axis=0)))
        if self._smooth_rect is not None:
            corners = self._smooth_rect + config.EMA_POINTER * (corners - self._smooth_rect)
        self._smooth_rect = corners
        rect = tuple(int(round(v)) for v in corners.tolist())
        x1, y1, x2, y2 = rect
        state.framing_roi = rect
        if (x2 - x1 < config.ROI_MIN_SIZE_RATIO * width
                or y2 - y1 < config.ROI_MIN_SIZE_RATIO * height):
            self._anchor, state.framing_progress = None, 0.0
            return

        tolerance = config.ROI_STILL_TOLERANCE * width
        if self._anchor is None or max(abs(a - b) for a, b in zip(rect, self._anchor)) > tolerance:
            self._anchor, self._anchor_since = rect, now
        held = now - self._anchor_since
        state.framing_progress = min(held / config.ROI_HOLD_SECONDS, 1.0)
        if held >= config.ROI_HOLD_SECONDS:
            self._add_region(self._anchor)
            self._stop_framing()
            self._roi_done = True

    # ---- Zaman Bazlı Debounce ve Cooldown ----

    def _reset_debounce(self):
        self._candidate, self._count = Gesture.NONE, 0
        self._run_since = self._clock()
        self._samples.clear()

    def _diverged(self):
        """Ham hareket GLITCH_SECONDS'tan uzun süredir kararlı hareketten farklıysa True."""
        return self._clock() - self._run_since >= config.GLITCH_SECONDS

    def _debounce(self, gesture):
        """Zaman bazlı kayan pencere çoğunluk oyu."""
        now = self._clock()
        if gesture is self._candidate:
            self._count += 1
        else:
            self._candidate, self._count, self._run_since = gesture, 1, now
        samples = self._samples
        samples.append((now, gesture))
        while samples and now - samples[0][0] > config.DEBOUNCE_WINDOW_SECONDS:
            samples.popleft()
        if len(samples) < config.DEBOUNCE_MIN_SAMPLES:
            return
        winner, votes = Counter(g for _, g in samples).most_common(1)[0]
        if votes >= config.DEBOUNCE_MIN_SHARE * len(samples) and winner is not self.state.gesture:
            self.state.gesture = winner
            self._fired = False

    def _trigger(self, gesture):
        now = self._clock()
        if self._fired or now - self._last_trigger < config.COOLDOWN_SECONDS:
            return
        if self.state.lights_off:
            return
        self.cycle_mode()
        self._fired = True
        self._last_trigger = now
