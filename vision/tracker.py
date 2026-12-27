"""MediaPipe Hands sarmalayıcısı ve düşük ışık algılama ön-işlemesi."""

import time

import cv2
import mediapipe as mp
import numpy as np

import config
from gestures.classify import hands_from_landmarks
from vision.filters import HandTrackBook

_LOW_LIGHT_STEPS = 10  # gamma tabloları faktörün 0.1'lik adımları için önceden hesaplanır


def _make_hands(tracking_confidence, max_hands):
    return mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=max_hands,
        model_complexity=config.HAND_MODEL_COMPLEXITY,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=tracking_confidence,
    )


class HandTracker:
    """Karedeki elleri MediaPipe Hands ile algılar, düşük ışıkta güçlendirir ve takip eder."""

    def __init__(self):
        self._hands = {}  # (loş model mi, geniş mi) -> Hands; ilk gerektiğinde kurulur
        self._use_dim = False
        # Ana döngü her kare günceller; algılama iş parçacığı okur (atamalar atomiktir).
        self.low_light_factor = 0.0
        self.wide = False  # True: ORB_MAX_HANDS el (ışık paslaşma, iki kişi)
        self.book = HandTrackBook()
        self.recorder = None  # LandmarkRecorder; aktifken ham landmark akışı kaydedilir
        self._gamma_luts = [
            self._gamma_lut(1.0 - (1.0 - config.LOW_LIGHT_GAMMA) * step / _LOW_LIGHT_STEPS)
            for step in range(_LOW_LIGHT_STEPS + 1)
        ]
        self._clahe = cv2.createCLAHE(
            clipLimit=config.LOW_LIGHT_CLAHE_CLIP, tileGridSize=config.LOW_LIGHT_CLAHE_GRID
        )

    @staticmethod
    def _gamma_lut(gamma):
        levels = np.arange(256, dtype=np.float32) / 255.0
        return np.round(np.power(levels, gamma) * 255.0).astype(np.uint8)

    def enhance(self, small_bgr, factor):
        """Yalnızca algılama kopyası: gamma LUT, gürültü bastırma, LAB L kanalında hafif CLAHE.

        Gamma ve CLAHE sensör gürültüsünü de büyüttüğü için önce hafif bulanıklaştırılır;
        CLAHE sonucu özgün L ile karıştırılır ("hafif"). Yeni dizi döndürür.
        """
        step = min(_LOW_LIGHT_STEPS, max(1, round(factor * _LOW_LIGHT_STEPS)))
        lifted = cv2.LUT(small_bgr, self._gamma_luts[step])
        if factor >= config.LOW_LIGHT_OFF:
            kernel = config.LOW_LIGHT_DENOISE_KERNEL
            lifted = cv2.GaussianBlur(lifted, (kernel, kernel), 0)
        lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
        lightness = lab[:, :, 0]
        mix = config.LOW_LIGHT_CLAHE_MIX
        lab[:, :, 0] = cv2.addWeighted(self._clahe.apply(lightness), mix, lightness, 1.0 - mix, 0.0)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _model(self, factor):
        """Karanlıkta takip güven eşiği gevşek model; geçişte titremesin diye histerezis var."""
        if factor > config.LOW_LIGHT_ON:
            self._use_dim = True
        elif factor < config.LOW_LIGHT_OFF:
            self._use_dim = False
        wide = self.wide
        key = (self._use_dim, wide)
        if key not in self._hands:
            confidence = (config.LOW_LIGHT_TRACKING_CONFIDENCE if self._use_dim
                          else config.MIN_TRACKING_CONFIDENCE)
            self._hands[key] = _make_hands(
                confidence, config.ORB_MAX_HANDS if wide else config.MAX_NUM_HANDS
            )
        return self._hands[key]

    def process(self, frame_bgr):
        """BGR karedeki elleri HandState listesi olarak döndürür (yoksa boş).

        Algılama küçültülmüş kopyada yapılır; noktalar verilen karenin pikselidir.
        Düşük ışık faktörü > 0 iken kopyaya gamma + CLAHE uygulanır.
        """
        factor = self.low_light_factor
        height, width = frame_bgr.shape[:2]
        if width > config.DETECT_WIDTH:
            size = (config.DETECT_WIDTH, round(height * config.DETECT_WIDTH / width))
            frame_bgr = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
        if factor > 0.0:
            frame_bgr = self.enhance(frame_bgr, factor)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._model(factor).process(rgb)

        raw = []
        sides = result.multi_handedness or ()
        for index, landmarks in enumerate(result.multi_hand_landmarks or ()):
            # Piksele çevirme, 16:9 en-boy oranının mesafeleri bozmasını önler.
            points = np.array(
                [(lm.x * width, lm.y * height) for lm in landmarks.landmark],
                dtype=np.float32,
            )
            side = sides[index].classification[0].label if index < len(sides) else None
            raw.append((side, points))
        now = time.perf_counter()
        recorder = self.recorder
        if recorder is not None:
            recorder.add(now, raw, (width, height))  # yalnızca bellekte liste ekler
        return self.book.update(hands_from_landmarks(raw), now)

    @staticmethod
    def draw(frame, hand):
        """El iskeletini karenin üzerine çizer."""
        pixels = hand.points.astype(int).tolist()
        for start, end in mp.solutions.hands.HAND_CONNECTIONS:
            cv2.line(frame, pixels[start], pixels[end], (255, 255, 255), round(2 * config.UI_SCALE))
        for point in pixels:
            cv2.circle(frame, point, round(4 * config.UI_SCALE), (0, 200, 255), -1)

    def close(self):
        for model in self._hands.values():
            model.close()
