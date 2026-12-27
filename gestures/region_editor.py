"""Bölge yönetimi: ekleme/silme, fareyle sürükleme/ölçekleme, ok tuşları, el MOVE/RESIZE, hover ve çubuk."""

import numpy as np

import config
from gestures import geometry
from gestures.classify import INDEX_TIP, Gesture, combine


class RegionEditorMixin:
    """GestureStateMachine için bölge düzenleme ve çubuk etkileşimi metotları.

    Saf domain katmanıdır: OpenCV/UI import etmez, tüm geometriyi gestures.geometry'den alır.
    """

    def clear_rois(self):
        """Tüm bölgeleri siler, tam ekran moduna döner (U ile geri alınabilir)."""
        self.finish_move()
        if self.state.regions:
            self._push_undo()
        self.state.regions = []
        self.state.editing_region_id = None
        self._select(None)
        self._stop_framing()

    def delete_region(self):
        """Seçili bölgeyi siler; kalanlardan sonuncusu seçilir. Hedef arka plansa hiçbir bölge silinmez."""
        self.finish_move()
        state = self.state
        idx = state.selected_region_idx
        if state.regions and idx is None:
            self.notify("SELECT A REGION FIRST")
        elif state.regions:
            self._push_undo()
            state.regions = state.regions[:idx] + state.regions[idx + 1:]
            state.editing_region_id = None
            self._select(len(state.regions) - 1 if state.regions else None)
        self._stop_framing()

    def select_region(self, number):
        """#number numaralı bölgeyi seçer; yoksa bir şey değişmez."""
        for idx, region in enumerate(self.state.regions):
            if region.id == number:
                self._select(idx)

    def select_background(self):
        """Hedefi arka plan (BG) yapar: mod, renk ve parlaklık yalnızca sahnenin kendi ışığını değiştirir."""
        self._select(None)

    def cycle_region(self):
        """Sıradaki hedefe geçer: BG -> ilk bölge -> ... -> son bölge -> BG."""
        idx = self.state.selected_region_idx
        following = 0 if idx is None else idx + 1
        self._select(following if following < len(self.state.regions) else None)

    def _select(self, idx):
        if idx != self.state.selected_region_idx:
            self.finish_move()
            self.state.selected_region_idx = idx
            self.state.editing_region_id = None  # seçim başka yoldan değişti: odak biter
            self.state.wheel_pick = None  # tekerlek işareti önceki bölgenindi
            self._pickup = None
            self._undo_tag = None  # iki hedefin art arda ayarı tek geri alma adımında birleşmesin

    def _add_region(self, bbox):
        """Etkin ışık ayarlarını miras alan bölge ekler ve seçer."""
        self._push_undo()
        state = self.state
        source = state.selected
        used = {region.id for region in state.regions}
        number = next(n for n in range(1, len(used) + 2) if n not in used)
        region = config.RegionState(
            id=number,
            bbox=bbox,
            mode=source.mode if source else config.MODES[state.mode_index],
            custom_rgb=source.custom_rgb if source else state.custom_rgb,
            brightness=source.brightness if source else state.dimmer,
        )
        state.regions = [*state.regions, region]
        self._select(len(state.regions) - 1)
        state.editing_region_id = region.id  # çubuk yeni bölgede hazır gelir

    def _focus(self, region):
        """Bölgeyi seçer ve Düzenleme Odağına kilitler."""
        self._select(self.state.regions.index(region))
        self.state.editing_region_id = region.id

    def _region_by_id(self, region_id):
        return next((r for r in self.state.regions if r.id == region_id), None)

    def _reshape(self, region, bbox):
        """Yeni bbox'ı uygular; bir taşıma işleminin ilk gerçek değişikliği tek undo adımı açar."""
        bbox = tuple(int(round(v)) for v in bbox)
        if bbox == region.bbox:
            return
        if not self._edit_saved:
            self._push_undo()
            self._edit_saved = True
        region.bbox = bbox

    @staticmethod
    def _shift_inside(bbox, frame_size):
        return geometry.shift_inside(bbox, frame_size)

    @staticmethod
    def _size_limits(bbox, frame_size):
        return geometry.size_limits(bbox, frame_size)

    def _scaled_size(self, bbox, size, scale, frame_size):
        return geometry.scaled_size(bbox, size, scale, frame_size)

    def _resized(self, bbox, width, height, frame_size):
        return geometry.resized(bbox, width, height, frame_size)

    @staticmethod
    def _contains(region, x, y, margin=0):
        return geometry.contains(region, x, y, margin)

    def _region_at(self, x, y, margin=config.REGION_SELECT_MARGIN):
        """Noktayı (sınır toleransıyla) kapsayan bölgelerden alanı en küçük olan."""
        best = None
        for region in self.state.regions:
            if geometry.contains(region, x, y, margin):
                x1, y1, x2, y2 = region.bbox
                area = (x2 - x1) * (y2 - y1)
                if best is None or area <= best[0]:  # eşit alanda üstteki (sonraki) kazanır
                    best = (area, region)
        return best[1] if best else None

    # ---- El ile MOVE / RESIZE ----

    def _start_move(self, region, resize=False):
        """MOVE (resize: RESIZE) düğmesi: bölge ele bağlanır; bitene kadar diğer el hareketleri bekler."""
        self.end_drag()
        self.state.moving_region_id = None if resize else region.id
        self.state.resizing_region_id = region.id if resize else None
        self._edit_saved = False
        self._move_grab = self._move_still = None
        self._move_armed = False
        self._move_fist = self._move_lost = None
        self._move_raw = Gesture.NONE
        self._clear_transient(include_lantern=True, include_three=True, reset_debounce=True)
        self.state.gesture = Gesture.NONE

    def finish_move(self):
        """MOVE ya da RESIZE modunu bölgenin şu anki hâliyle bitirir; ikisi de açık değilse False."""
        state = self.state
        if state.held_region_id is None:
            return False
        notice = "REGION PLACED" if state.resizing_region_id is None else "REGION RESIZED"
        state.moving_region_id = state.resizing_region_id = None
        self.end_drag()
        self._stop_hold()
        self._stop_toolbar()
        self._reset_dimmer_lock()
        self._reset_debounce()
        state.gesture = Gesture.NONE
        self._fired = True
        # Onay anındaki poz bırakılmadan yeni bir şey (ör. yeniden MOVE, yeni bölge) başlatmasın.
        self._move_release = None if self._move_raw is Gesture.NONE else self._move_raw
        self.notify(notice)
        return True

    def _resolve_move_input(self, hands, resizing):
        """MOVE/RESIZE için aktif elleri, ölçü değerini ve tutuş anahtarını çıkarır."""
        if resizing:
            hands = hands[:2]
            if len(hands) < 2:
                return None
            pinching = all(hand.is_pinching for hand in hands)
            a, b = (hand.pinch_point if pinching else hand.center for hand in hands)
            value = np.array([abs(a[0] - b[0]), abs(a[1] - b[1])], dtype=float)
            key = (pinching, *sorted(str(hand.hand_id) for hand in hands))
            return hands, value, key
        held = self._move_grab[0] if self._move_grab else None
        chosen = next((hand for hand in hands if (hand.hand_id,) == held), hands[0])
        return [chosen], np.array(chosen.center), (chosen.hand_id,)

    def _apply_move_transform(self, region, value, start, bbox, resizing, frame_size):
        """Ölçülen el değerine göre bölgeyi kaydırır veya merkezinden boyutlandırır."""
        if resizing:
            # Fark eklenir, oran alınmaz: eller aynı hizada başlasa da (dikey açıklık 0) kutu ezilmez.
            wider, taller = (value - start) * config.REGION_MOVE_GAIN
            new_bbox = geometry.resized(
                bbox, bbox[2] - bbox[0] + wider, bbox[3] - bbox[1] + taller, frame_size
            )
        else:
            dx, dy = value - start
            new_bbox = geometry.shift_inside(
                (bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy), frame_size
            )
        self._reshape(region, new_bbox)

    def _update_move_confirmation(self, hands, value, now, resizing, frame_size):
        """El sabit kaldığında onay halkasını doldurur ve tamamlanınca modu kapatır."""
        anchor, since = self._move_still
        if np.abs(value - anchor).max() > config.REGION_MOVE_STILL_TOLERANCE * frame_size[0]:
            self._move_still, self._move_armed = (value, now), True
            return
        held = (now - since) / config.REGION_MOVE_STILL_SECONDS
        if not self._move_armed or held < 0.25:
            return  # düğmeden yeni gelen el, hareket etmeden onaylamış sayılmaz
        if held >= 1.0:
            self.finish_move()
            return
        self.state.hold_point = tuple(float(v) for v in np.mean([h.center for h in hands], axis=0))
        self.state.hold_progress = held
        self.state.hold_label = "SET SIZE" if resizing else "PLACE"

    def _update_move(self, hands, now, frame_size):
        """MOVE: bir el bölgeyi taşır, boyut değişmez. RESIZE: iki elin yatay/dikey açıklığı boyutu değiştirir."""
        state = self.state
        resizing = state.resizing_region_id is not None
        region = self._region_by_id(state.held_region_id)
        if region is None:
            self.finish_move()
            return
        self._move_raw = combine(hands)
        self._stop_hold()
        if state.dragging_region_id is not None:  # fare sürüklüyor: el, bırakılınca yeniden tutar
            self._move_grab = self._move_fist = self._move_lost = None
            return
        if not hands:
            self._move_grab = self._move_fist = None
            self._move_lost = now if self._move_lost is None else self._move_lost
            if now - self._move_lost >= config.REGION_MOVE_LOST_SECONDS:
                self.finish_move()
            return
        self._move_lost = None
        if any(hand.pose is Gesture.FIST for hand in hands):
            self._move_fist = now if self._move_fist is None else self._move_fist
            if now - self._move_fist >= config.REGION_MOVE_FIST_SECONDS:
                self.finish_move()
            return  # el kapanırken bölge kaymasın
        self._move_fist = None

        resolved = self._resolve_move_input(hands, resizing)
        if resolved is None:
            self._move_grab = None  # ikinci el dönünce kutu şu anki hâlinden devam eder
            return
        active_hands, value, key = resolved
        if self._move_grab is None or self._move_grab[0] != key:
            self._move_grab = (key, value, region.bbox)
            self._move_value = value
            self._move_still = (value, now)
        _, start, bbox = self._move_grab
        gap = value - self._move_value
        speed = min(float(np.abs(gap).max()) / (config.REGION_MOVE_FAST_STEP * frame_size[0]), 1.0)
        follow = config.EMA_POINTER + (config.REGION_MOVE_FAST_EMA - config.EMA_POINTER) * speed
        self._move_value = value = self._move_value + follow * gap
        self._apply_move_transform(region, value, start, bbox, resizing, frame_size)
        self._update_move_confirmation(active_hands, value, now, resizing, frame_size)

    # ---- Fare ve klavye ile düzenleme ----

    def begin_drag(self, x, y):
        """Fare basıldı: tutamak boyutlandırmayı, bölge içi taşımayı başlatır; boşluk hedefi arka plan yapar."""
        self.end_drag()
        state = self.state
        margin = config.REGION_HANDLE_MARGIN
        held = self._region_by_id(state.held_region_id)
        if held is not None:
            x1, y1, x2, y2 = held.bbox
            if x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin:
                resizing = state.resizing_region_id is not None
                grips = geometry.handles(held.bbox).items() if resizing else ()
                grip = next(
                    (g for g, (hx, hy) in grips if max(abs(x - hx), abs(y - hy)) <= margin),
                    (0, 0),
                )
                state.dragging_region_id = held.id
                self._drag = (grip, (x, y), held.bbox, resizing)
                return True  # _edit_saved sıfırlanmaz: mod boyunca her şey tek undo adımıdır
        self.finish_move()
        for region in sorted(reversed(state.regions), key=lambda r: r is not state.selected):
            for grip, (hx, hy) in geometry.handles(region.bbox).items():
                if max(abs(x - hx), abs(y - hy)) <= margin and (all(grip) or region is state.selected):
                    return self._grab(region, grip, (x, y))
        if geometry.hit(state.toolbar_rects, x, y) is not None:
            return False  # çubuk kutunun dışındadır: düğmeye tıklamak seçimi bozmasın
        region = self._region_at(x, y, margin=0)
        if region is None:
            self.select_background()
            return False
        return self._grab(region, (0, 0), (x, y))

    def _grab(self, region, grip, origin):
        self._select(self.state.regions.index(region))
        self.state.dragging_region_id = region.id
        self._drag = (grip, origin, region.bbox, False)
        self._edit_saved = False
        return True

    def _drag_centered(self, region, x, y, ox, oy, across, down, bbox, frame_size, keep_ratio):
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        wider = 2 * (abs(x - cx) - abs(ox - cx)) if across or not down else 0
        taller = 2 * (abs(y - cy) - abs(oy - cy)) if down or not across else 0
        size = x2 - x1, y2 - y1
        if keep_ratio and bool(across) == bool(down):
            scale = 1 + (wider * size[0] + taller * size[1]) / max(size[0] ** 2 + size[1] ** 2, 1)
            size = geometry.scaled_size(bbox, size, scale, frame_size)
        else:
            size = size[0] + wider, size[1] + taller
        self._reshape(region, geometry.resized(bbox, *size, frame_size))

    def _drag_edges(self, region, dx, dy, across, down, bbox, frame_size, keep_ratio):
        x1, y1, x2, y2 = bbox
        width, height = frame_size
        min_w, min_h = config.ROI_MIN_SIZE_RATIO * width, config.ROI_MIN_SIZE_RATIO * height
        if keep_ratio and across and down:
            old_w, old_h = max(x2 - x1, 1), max(y2 - y1, 1)
            scale = 1 + (across * dx * old_w + down * dy * old_h) / (old_w ** 2 + old_h ** 2)
            room_w = width - 1 - x1 if across > 0 else x2
            room_h = height - 1 - y1 if down > 0 else y2
            scale = min(max(scale, min_w / old_w, min_h / old_h), room_w / old_w, room_h / old_h)
            dx, dy = across * (scale - 1) * old_w, down * (scale - 1) * old_h
        if across > 0:
            x2 = min(max(x2 + dx, x1 + min_w), width - 1)
        elif across < 0:
            x1 = max(min(x1 + dx, x2 - min_w), 0)
        if down > 0:
            y2 = min(max(y2 + dy, y1 + min_h), height - 1)
        elif down < 0:
            y1 = max(min(y1 + dy, y2 - min_h), 0)
        self._reshape(region, (x1, y1, x2, y2))

    def drag_to(self, x, y, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT), keep_ratio=False):
        """Fare sürükleniyor: bölge kare içinde ve en küçük boyutun üstünde kalır."""
        if self.state.dragging_region_id is None:
            return
        region = self._region_by_id(self.state.dragging_region_id)
        if region is None:
            self.end_drag()
            return
        (across, down), (ox, oy), bbox, centered = self._drag
        if centered:
            self._drag_centered(region, x, y, ox, oy, across, down, bbox, frame_size, keep_ratio)
            return
        dx, dy = x - ox, y - oy
        if not across and not down:
            x1, y1, x2, y2 = bbox
            self._reshape(region, geometry.shift_inside((x1 + dx, y1 + dy, x2 + dx, y2 + dy), frame_size))
            return
        self._drag_edges(region, dx, dy, across, down, bbox, frame_size, keep_ratio)

    def end_drag(self):
        """Fare bırakıldı."""
        self.state.dragging_region_id = None

    def scale_selected(self, x, y, notches, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT), axis=None):
        """Fare tekerleği: imleç seçili bölgenin üzerindeyse onu merkezinden büyütür/küçültür."""
        region = self.state.selected
        if region is None or self.state.transforming_id is not None or not geometry.contains(region, x, y):
            return
        x1, y1, x2, y2 = region.bbox
        size = x2 - x1, y2 - y1
        if self._wheel_box is not None and self._wheel_box[:2] == (region.id, region.bbox):
            size = self._wheel_box[2]
        scale = config.REGION_WHEEL_STEP ** notches
        if axis is None:
            size = geometry.scaled_size(region.bbox, size, scale, frame_size)
        else:
            index = 0 if axis == "width" else 1
            low, high = (limit[index] for limit in geometry.size_limits(region.bbox, frame_size))
            side = min(max(size[index] * scale, low), high)
            size = (side, size[1]) if index == 0 else (size[0], side)
        bbox = geometry.resized(region.bbox, *size, frame_size)
        if bbox != region.bbox:
            self._push_undo(f"scale {axis}")
            region.bbox = bbox
        self._wheel_box = (region.id, bbox, size)

    def nudge_selected(self, dx, dy, resize=False, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT)):
        """Ok tuşu: seçili bölgeyi (dx, dy) yönünde bir adım kaydırır veya boyutlandırır."""
        region = self.state.selected
        if region is None or self.state.transforming_id is not None:
            return
        x1, y1, x2, y2 = region.bbox
        step = config.REGION_KEY_STEP
        if resize:  # ekranda yukarı negatiftir, yukarı ok ise büyütür
            bbox = geometry.resized(region.bbox, x2 - x1 + dx * step, y2 - y1 - dy * step, frame_size)
        else:
            bbox = geometry.shift_inside(
                (x1 + dx * step, y1 + dy * step, x2 + dx * step, y2 + dy * step), frame_size
            )
        bbox = tuple(int(round(v)) for v in bbox)
        if bbox != region.bbox:
            self._push_undo("stretch" if resize else "nudge")
            region.bbox = bbox

    # ---- Çubuk (toolbar) ve bölge odağı (hover) ----

    def _update_toolbar(self, hands, now, frame_size):
        """Odaktaki bölgenin çubuğunda işaret parmağı bir düğmede durursa o bölgeye uygular."""
        state = self.state
        region = state.editing
        if region is None or state.lights_off:
            if state.toolbar_rects or self._tb_button is not None:
                self._stop_toolbar()
            return False
        rects = geometry.layout(region.bbox, frame_size)
        state.toolbar_rects = tuple(rects)
        if now - self._last_widget >= config.REGION_WIDGET_COOLDOWN:
            state.toolbar_fired = None

        if self._candidate is not Gesture.DIMMER or len(hands) != 1:
            if len(hands) != 1 or self._diverged():
                self._reset_toolbar_dwell()
            return False
        tip = hands[0].points[INDEX_TIP]
        button = geometry.hit(rects, float(tip[0]), float(tip[1]))
        if button is None:
            if self._tb_button is not None:
                if self._tb_miss is None:
                    self._tb_miss = now
                if now - self._tb_miss > config.MODE_SWITCH_GRACE:
                    self._reset_toolbar_dwell()
                    return False
                return True
            return False
        self._tb_miss = None
        if button != self._tb_button:
            self._tb_button, self._tb_since, self._tb_done = button, now, False
        kind, value, _ = geometry.buttons()[button]
        dwell = (config.REGION_CLOSE_DWELL_SECONDS if kind == "close"
                 else config.REGION_TOGGLE_DWELL_SECONDS)
        if self._tb_done:
            state.toolbar_hover, state.toolbar_progress = button, 0.0
            return True
        held = now - self._tb_since
        state.toolbar_hover = button
        state.toolbar_progress = min(held / dwell, 1.0)
        if held >= dwell and now - self._last_widget >= config.REGION_WIDGET_COOLDOWN:
            self._apply_widget(region, kind, value)
            self._last_widget = now
            self._tb_since, self._tb_done = now, True
            state.toolbar_fired = button
            state.toolbar_progress = 0.0
        return True

    def _stop_toolbar_dwell(self):
        self._reset_toolbar_dwell()

    def _reset_toolbar_dwell(self):
        self._tb_button, self._tb_miss, self._tb_done = None, None, False
        self.state.toolbar_hover = None
        self.state.toolbar_progress = 0.0

    def _apply_widget(self, region, kind, value):
        """Güç: bölgeyi aç/kapa. Şekil: dikdörtgen <-> elips. Taşıma/boyut: ele bağlar. X: siler."""
        state = self.state
        if kind == "toggle":
            self._push_undo()
            region.enabled = not region.enabled
            return
        if kind == "shape":
            self._push_undo()
            region.shape = "rect" if region.shape == "ellipse" else "ellipse"
            return
        if kind in ("move", "resize"):
            self._start_move(region, resize=kind == "resize")
            return
        if kind != "close":
            return
        self._push_undo()
        state.regions = [r for r in state.regions if r is not region]
        state.editing_region_id = None
        state.wheel_pick = None
        self._select(len(state.regions) - 1 if state.regions else None)
        self._stop_framing()
        self._stop_toolbar()

    def _update_hover(self, hands, now, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT)):
        """İşaret parmağı bir bölgede (veya boşlukta) sabit durursa Düzenleme Odağı değişir."""
        state = self.state
        if self._candidate is not Gesture.DIMMER or len(hands) != 1:
            if len(hands) != 1 or self._diverged():
                self._stop_hover()
            return False

        tip = hands[0].points[INDEX_TIP]
        x, y = (float(v) for v in tip)
        region = self._region_at(x, y)
        editing = state.editing
        if region is None and editing is None:
            self._stop_hover()
            return False
        if region is editing and region is not None:
            self._stop_hover()
            return False

        tolerance = config.ROI_STILL_TOLERANCE * frame_size[0]
        moved = (region is not self._hover_region
                 or self._hover_anchor is None
                 or max(abs(x - self._hover_anchor[0]), abs(y - self._hover_anchor[1])) > tolerance)
        if moved:
            if self._hover_done and region is self._hover_region:
                return False
            self._hover_region, self._hover_anchor, self._hover_since = region, (x, y), now
            self._hover_done = False
        if self._hover_done:
            return False

        held = now - self._hover_since
        if held < config.REGION_SELECT_HOLD_SECONDS:
            state.hover_point = (x, y)
            state.hover_progress = held / config.REGION_SELECT_HOLD_SECONDS
            state.hover_exit = region is None
            return True
        self._hover_done = True
        state.hover_point, state.hover_progress, state.hover_exit = None, 0.0, False
        if region is None:
            self.select_background()
        else:
            self._focus(region)
        self._pickup = hands[0].pinch_ratio
        return False
