"""Hiyerarşik durum makinesi (HSM) etkileşim modları: Transform, OrbPass, Lantern, Locked, Lighting."""

import config
from gestures.classify import Gesture


class InteractionMode:
    """Etkileşim modu arayüzü. Her mod yalnızca kendi sorumluluğunu yürütür."""

    def update(self, machine, hands, now, frame_size):
        raise NotImplementedError


class RegionTransformMode(InteractionMode):
    """MOVE / RESIZE aktifken eller yalnızca tutulan bölgeyi taşır veya boyutlandırır."""

    def update(self, machine, hands, now, frame_size):
        if hands:
            machine._last_hand = now
        machine._update_move(hands, now, frame_size)
        return machine.state


class OrbPassMode(InteractionMode):
    """ORB_PASS: tüm aydınlatma hareketleri ve otomatik kilit kesin biçimde bastırılır."""

    def update(self, machine, hands, now, frame_size):
        machine._last_hand = now
        return machine.state


class LanternMode(InteractionMode):
    """El Feneri: fener açıkken diğer aydınlatma hareketleri bekler."""

    def update(self, machine, hands, now, frame_size):
        machine._last_hand = now
        machine._fired = True
        return machine.state


class LockedMode(InteractionMode):
    """Kilitli mod: yalnızca Shaka kilidi açar, geçici etkileşimler kapalı tutulur."""

    def update(self, machine, hands, now, frame_size):
        machine._clear_transient()
        return machine.state


class LightingMode(InteractionMode):
    """Açık LIGHTING modu: bölge çizimi, zafer, tutma, çubuk, hover, dimmer, renk tekeri ve spot."""

    def update(self, machine, hands, now, frame_size):
        state = machine.state
        gesture = state.gesture
        if gesture is Gesture.PINCH_PAIR:
            if len(hands) >= 2 and hands[0].is_pinching and hands[1].is_pinching:
                machine._select_roi(hands[:2], frame_size, now)
        else:
            machine._stop_framing()
            machine._roi_done = False

        current = machine._candidate is gesture
        machine._update_victory(gesture, hands, current, now)
        machine._update_hold(gesture, hands)
        self._update_pointer_and_dimmer(machine, gesture, hands, current, now, frame_size)

        if gesture is Gesture.COLOR_WHEEL and not state.lights_off:
            if current and len(hands) >= 2:
                machine._update_wheel(hands[:2], frame_size)
        else:
            machine._stop_wheel()

        machine._update_spot(gesture, hands)
        return state

    @staticmethod
    def _update_pointer_and_dimmer(machine, gesture, hands, current, now, frame_size):
        state = machine.state
        holding = not state.painting and machine._update_toolbar(hands, now, frame_size)
        if state.painting:
            machine._stop_toolbar()  # odaktaki bölge korunur, çizim bitince çubuğu geri gelir
            machine._stop_hover()
        elif holding:
            machine._stop_hover()
        else:
            holding = machine._update_hover(hands, now, frame_size)

        if gesture is Gesture.DIMMER and current:
            hand = next((h for h in hands if h.pose is Gesture.DIMMER), None)
            if hand and machine._dimmer_unlocked(hand.pinch_ratio) and not holding and not state.lights_off:
                machine._dim(hand.pinch_ratio)
        elif gesture is not Gesture.DIMMER:
            machine._reset_dimmer_lock()
