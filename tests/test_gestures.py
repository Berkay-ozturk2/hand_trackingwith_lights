"""Tek ve iki el hareket sınıflandırması (detector.classify / detector.combine)."""
import numpy as np

import config
from detector import Gesture, HandState, classify, combine


def make_hand(fingers, pinching=False, pinch_ratio=1.0, together=False, ok_sign=False):
    """Sınıflandırıcının baktığı alanlarla sentetik bir HandState üretir."""
    return HandState(
        finger_count=sum(fingers),
        fingers=tuple(fingers),
        pinch_ratio=pinch_ratio,
        points=np.zeros((21, 2), dtype=np.float32),
        reference=100.0,
        is_pinching=pinching,
        finger_gap=0.1 if together else 0.5,
        is_fingers_together=together,
        is_fingers_spread=sum(fingers[1:]) == 4 and not together,
        is_ok_sign=ok_sign,
    )


FIST = (False, False, False, False, False)
OPEN = (True, True, True, True, True)
VICTORY = (False, True, True, False, False)
DIMMER = (True, True, False, False, False)
SHAKA = (True, False, False, False, True)
THREE = (False, True, True, True, False)


def test_classify_none_for_missing_hand():
    assert classify(None) is Gesture.NONE


def test_classify_single_hand_poses():
    assert classify(make_hand(FIST)) is Gesture.FIST
    assert classify(make_hand(OPEN)) is Gesture.OPEN
    assert classify(make_hand(VICTORY)) is Gesture.VICTORY
    assert classify(make_hand(DIMMER)) is Gesture.DIMMER
    assert classify(make_hand(SHAKA)) is Gesture.SHAKA
    assert classify(make_hand(OPEN, together=True)) is Gesture.TOGETHER


def test_three_needs_open_thumb_index_gap():
    wide = make_hand(THREE, pinch_ratio=config.OK_SIGN_MAX_PINCH + 0.5)
    assert classify(wide) is Gesture.THREE


def test_ok_sign_has_priority():
    assert classify(make_hand(THREE, pinch_ratio=0.05, ok_sign=True)) is Gesture.OK_SIGN


def test_closed_pinch_is_not_a_fist():
    assert classify(make_hand(FIST, pinching=True)) is Gesture.NONE


def test_combine_single_hand():
    assert combine([]) is Gesture.NONE
    assert combine([make_hand(FIST)]) is Gesture.FIST
    # Tek elde bitişik parmaklar açık el sayılır.
    assert combine([make_hand(OPEN, together=True)]) is Gesture.OPEN


def test_combine_two_hands():
    assert combine([make_hand(OPEN), make_hand(OPEN)]) is Gesture.OPEN_PAIR
    assert combine([make_hand(VICTORY), make_hand(VICTORY)]) is Gesture.VICTORY_PAIR
    assert combine([make_hand(DIMMER), make_hand(OPEN)]) is Gesture.COLOR_WHEEL
    pinch = make_hand(DIMMER, pinching=True, pinch_ratio=0.05)
    assert combine([pinch, pinch]) is Gesture.PINCH_PAIR


def test_two_hands_ignore_single_hand_commands():
    # İki el varken tek el komutları (yumruk vb.) tetiklenmez.
    assert combine([make_hand(FIST), make_hand(FIST)]) is Gesture.NONE


def test_combine_uses_only_first_two_hands():
    hands = [make_hand(OPEN), make_hand(OPEN), make_hand(FIST)]
    assert combine(hands) is Gesture.OPEN_PAIR
