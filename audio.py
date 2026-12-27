"""Ses analizi: mikrofondan seviye, 3 bant enerjisi ve bas vuruşu (beat).

Analiz `sounddevice` callback iş parçacığında çalışır; ana döngü yalnızca en son durumu
`get_state()` ile kilitsiz okur (değiştirilemez bir kayıt, tek atama = atomik).
Mikrofon yoksa, izin verilmezse veya cihaz koparsa hiçbir şey fırlatılmaz: durum
`nomic` olur ve ışıklar nötr kalır.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import NamedTuple

import numpy as np

import config

_REFERENCE_BLOCK = 1024 / 44100.0  # yumuşatma katsayılarının tanımlandığı blok süresi (sn)
_BEAT_FLASH_SECONDS = 0.10  # `beat` bayrağının açık kaldığı akış süresi
_STALL_SECONDS = 1.5  # callback bu kadar susarsa cihaz koptu sayılır
_MIN_SAMPLES = 64
_VIRTUAL_MICS = ("camo", "iriun", "droidcam", "obs", "virtual", "epoccam", "ndi")


class AudioState(NamedTuple):
    """Ana döngünün okuduğu anlık ses durumu (hepsi 0..1)."""

    level: float = 0.0
    bass: float = 0.0
    mid: float = 0.0
    treble: float = 0.0
    beat: bool = False  # son ~0.1 sn içinde vuruş oldu
    beat_id: int = 0  # her vuruşta artar; kareler arasında vuruş kaçırmamak için
    available: bool = False  # mikrofon verisi akıyor
    spectrum: tuple = ()  # AUDIO_SPECTRUM_BANDS logaritmik bant (pes -> tiz), 0..1


_SILENT = AudioState()


class _LoopbackHandle:
    """pyaudiowpatch akışını sounddevice akışı gibi stop()/close() ile kapatılabilir yapar."""

    def __init__(self, pa, stream):
        self._pa, self._stream = pa, stream

    def stop(self):
        self._stream.stop_stream()

    def close(self):
        try:
            self._stream.close()
        finally:
            self._pa.terminate()


class AudioReactiveAnalyzer:
    """Mikrofonu dinler (veya feed_samples ile örnek alır) ve ses durumunu üretir."""

    def __init__(self, blocksize=None, noise_floor=None, device=None, source=None):
        self.blocksize = blocksize or config.AUDIO_BLOCKSIZE
        self.noise_floor = config.AUDIO_NOISE_FLOOR if noise_floor is None else noise_floor
        self.device = device
        self.source = (source or config.AUDIO_SOURCE).upper()  # "SYS" (WASAPI loopback) | "MIC"
        self.device_name = ""
        self.rms = 0.0  # son bloğun ham RMS değeri (debug göstergesi)
        self.note = ""  # ör. loopback açılamayıp MIC'e düşüldü
        self._streaming = False
        self.error = ""
        self._state = _SILENT
        self._stream = None
        self._lock = threading.Lock()  # durum alanları için, kısa tutulur; get_state kullanmaz
        # Aygıt açma/kapama sırayla yapılır: yenisi, eskisi kapanmadan açılmaz. Önce bu kilit alınır.
        self._device_lock = threading.Lock()
        self._closing = []  # kapatılmayı bekleyen akışlar
        self._session = 0  # her start/stop'ta artar; eskimiş açılış ve callback'ler yok sayılır
        self._wanted = False
        self._device_rate = 0
        self._last_feed = 0.0
        self._window_cache = {}
        self._reset_analysis()

    # --- Durum ---------------------------------------------------------------------------

    @property
    def status(self):
        """'off' | 'starting' | 'ok' | 'nomic' (HUD'daki NO MIC için)."""
        if not self._wanted:
            return "off"
        if self.error:
            return "nomic"
        if self.source == "SYS" and self._streaming:
            return "ok"  # loopback sessizken callback hiç gelmez; bu bir arıza değildir
        if self._last_feed == 0.0:
            return "starting"
        if time.monotonic() - self._last_feed > _STALL_SECONDS:
            return "nomic"
        return "ok"

    def get_state(self):
        """Son ses durumu; kilit beklemez. Veri akmıyorsa sessiz/nötr durum döner."""
        if self._last_feed and time.monotonic() - self._last_feed > _STALL_SECONDS:
            # WASAPI loopback'te müzik duraklayınca callback susar: eski ham RMS debug
            # göstergesinde takılı kalmasın.
            self.rms = 0.0
            return _SILENT
        return self._state

    # --- Mikrofon ------------------------------------------------------------------------

    def start(self):
        """Kaynağı arka planda açar; döngüyü bekletmez. Hata olursa status 'nomic' olur."""
        with self._lock:
            if not self._wanted:
                self._start_locked()

    def stop(self):
        """Kaynağı bırakır ve durumu sıfırlar."""
        with self._lock:
            self._stop_locked()

    def _start_locked(self, reset=False):
        self._wanted = True
        self._session += 1
        self.error = ""
        self.note = ""
        self._last_feed = 0.0
        threading.Thread(target=self._open, args=(self._session, reset), name="audio-open",
                         daemon=True).start()

    def _stop_locked(self):
        self._wanted = False
        self._session += 1
        self._clear_state()
        self._streaming = False
        stream, self._stream = self._stream, None
        if stream is not None:
            self._closing.append(stream)
            threading.Thread(target=self._close_pending, name="audio-close", daemon=True).start()

    def _clear_state(self):
        self._state = _SILENT
        self._last_feed = 0.0
        self.rms = 0.0

    def set_source(self, source):
        """SYS <-> MIC geçişi; çalışıyorsa yeni kaynakla yeniden başlatır."""
        source = source.upper()
        with self._lock:
            if not self._wanted:
                self.source = source
                self._reset_analysis()
            elif source != self.source:
                self._stop_locked()
                self.source = source
                self._start_locked(reset=True)  # analiz, eski akış kapandıktan sonra sıfırlanır

    def toggle_source(self):
        self.set_source("MIC" if self.source == "SYS" else "SYS")
        return self.source

    def _open(self, session, reset=False):
        with self._device_lock:
            self._drain_closing()
            with self._lock:
                if session != self._session:
                    return  # sırada beklerken kapatıldı ya da kaynak değişti
                source = self.source
                self._clear_state()  # kapanan akışın son bloğu yeni oturuma taşınmasın
                if reset:
                    self._reset_analysis()
            stream = None
            if source == "SYS":
                try:
                    stream = self._open_loopback(session)
                except Exception as exc:  # paket yok, loopback aygıtı yok...
                    with self._lock:
                        if session != self._session:
                            return  # kullanıcının yeni seçimi ezilmesin
                        self.note = f"loopback: {str(exc) or exc.__class__.__name__}"
                        self.source = "MIC"
                        self._reset_analysis()
            if stream is None:
                try:
                    stream = self._open_mic(session)
                except Exception as exc:  # mikrofon yok, izin yok, sürücü hatası...
                    with self._lock:
                        if session == self._session:
                            self.error = str(exc) or exc.__class__.__name__
                    return
            with self._lock:
                if session == self._session:
                    self._stream = stream
                    self._streaming = True
                    return
            self._close(stream)  # açılırken kapatma istendi

    def _close_pending(self):
        with self._device_lock:
            self._drain_closing()

    def _drain_closing(self):
        """Bekleyen akışları kapatır; _device_lock tutulurken çağrılır."""
        with self._lock:
            streams, self._closing = self._closing, []
        for stream in streams:
            self._close(stream)

    def _open_mic(self, session):
        import sounddevice as sd

        device = self.device if self.device is not None else self._real_input_device(sd)
        info = sd.query_devices(device, "input")
        rate = int(info["default_samplerate"])
        self._device_rate = rate  # ilk callback start() dönmeden gelebilir
        self.device_name = str(info["name"])
        stream = sd.InputStream(
            device=device, channels=1, samplerate=rate,
            blocksize=self.blocksize, dtype="float32",
            callback=lambda indata, *_: self._on_samples(session, indata[:, 0], self._stream_rate()),
        )
        stream.start()
        return stream

    @staticmethod
    def _real_input_device(sd):
        """Varsayılan giriş Camo/Iriun gibi sanal mikrofonsa gerçek bir giriş cihazı seç."""
        try:
            default = sd.query_devices(kind="input")
            if not any(v in str(default["name"]).lower() for v in _VIRTUAL_MICS):
                return None
            for index, info in enumerate(sd.query_devices()):
                name = str(info["name"]).lower()
                if info["max_input_channels"] > 0 and not any(v in name for v in _VIRTUAL_MICS) \
                        and "loopback" not in name and "stereo mix" not in name \
                        and "stereo kar" not in name:
                    return index
        except Exception:
            pass
        return None

    def _open_loopback(self, session):
        """Aktif Windows çıkış aygıtının sesini WASAPI loopback ile yakalar (pyaudiowpatch)."""
        import pyaudiowpatch as pyaudio

        pa = pyaudio.PyAudio()
        try:
            info = pa.get_default_wasapi_loopback()
            channels = max(1, int(info["maxInputChannels"]))
            rate = int(info["defaultSampleRate"])
            self._device_rate = rate
            self.device_name = str(info["name"])

            def callback(data, frame_count, time_info, status):
                x = np.frombuffer(data, np.float32)
                if channels > 1:
                    x = x[: x.size - x.size % channels].reshape(-1, channels).mean(axis=1)
                self._on_samples(session, x, rate)
                return (None, pyaudio.paContinue)

            stream = pa.open(format=pyaudio.paFloat32, channels=channels, rate=rate, input=True,
                             input_device_index=int(info["index"]),
                             frames_per_buffer=self.blocksize, stream_callback=callback)
        except Exception:
            pa.terminate()
            raise
        return _LoopbackHandle(pa, stream)

    @staticmethod
    def _close(stream):
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass

    def _on_samples(self, session, samples, rate):
        """Akış callback'i; kapatılmakta olan eski akışın verisini yok sayar."""
        if session != self._session:
            return
        try:
            self.feed_samples(samples, rate)
        except Exception as exc:  # callback içinde istisna akışı öldürür
            self.error = str(exc) or exc.__class__.__name__

    def _stream_rate(self):
        return self._device_rate or 44100

    # --- Analiz --------------------------------------------------------------------------

    def _reset_analysis(self) -> None:
        self._rate = 0
        self._history = deque()  # (süre, (seviye, bas, mid, tiz, *spektrum)) AGC penceresi
        self._history_seconds = 0.0
        self._flux_recent = deque()  # (süre, spectral flux) adaptif vuruş eşiği için
        self._flux_recent_seconds = 0.0
        self._prev_spec: np.ndarray | None = None
        self._smooth = np.zeros(4 + config.AUDIO_SPECTRUM_BANDS, np.float64)
        self._clock = 0.0  # akış zamanı (örneklerden), duvar saatinden bağımsız
        self._last_beat = -1e9
        self._beat_id = 0

    def feed_samples(self, samples, samplerate: int) -> bool | None:
        """Bir örnek bloğunu analiz eder ve durumu günceller (callback dışında da çağrılabilir)."""
        x = np.asarray(samples, np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        n = x.size
        if n < _MIN_SAMPLES or samplerate <= 0:
            return None
        self._rate = samplerate
        duration = n / float(samplerate)
        x = x - x.mean()

        rms = float(np.sqrt(np.mean(x * x)))
        self.rms = rms
        if rms < self.noise_floor:
            raw = np.zeros_like(self._smooth)
            self._prev_spec = None
            flux = 0.0
        else:
            band_rms, flux = self._analyze_spectrum(x, samplerate)
            raw = np.concatenate(([rms], band_rms))
            raw = np.maximum(raw - 0.5 * self.noise_floor, 0.0)

        # AGC: son AUDIO_AGC_SECONDS içindeki tepe değere göre normalize et.
        self._history.append((duration, raw))
        self._history_seconds += duration
        while self._history_seconds - self._history[0][0] >= config.AUDIO_AGC_SECONDS:
            self._history_seconds -= self._history.popleft()[0]
        peak = np.max([values for _, values in self._history], axis=0)
        # Spektrum bantları tek başına normalize edilseydi zayıf bantlar (pencere sızıntısı) da 1'e
        # çıkar, spektrumun şekli kaybolurdu: bölen, en güçlü bandın belirli bir payından az olamaz.
        peak[4:] = np.maximum(peak[4:], config.AUDIO_SPECTRUM_SHARE * peak[4:].max())
        norm = np.clip(raw / np.maximum(peak, config.AUDIO_AGC_MIN_RANGE), 0.0, 1.0)

        beat = self._detect_beat(float(norm[1]), float(norm[0]), flux, duration)
        self._clock += duration

        # Asimetrik yumuşatma; katsayı blok süresinden bağımsız olacak biçimde ölçeklenir.
        scale = duration / _REFERENCE_BLOCK
        attack = 1.0 - (1.0 - config.AUDIO_ATTACK) ** scale
        release = 1.0 - (1.0 - config.AUDIO_RELEASE) ** scale
        alpha = np.where(norm > self._smooth, attack, release)
        self._smooth += alpha * (norm - self._smooth)

        s = self._smooth
        self._last_feed = time.monotonic()
        self._state = AudioState(
            float(s[0]), float(s[1]), float(s[2]), float(s[3]),
            self._clock - self._last_beat <= _BEAT_FLASH_SECONDS, self._beat_id, True,
            tuple(s[4:].tolist()),
        )
        return beat

    def _analyze_spectrum(self, x: np.ndarray, rate: int) -> tuple[np.ndarray, float]:
        """Tek FFT ile bant RMS'lerini ve yarı-doğrultulmuş bant-sınırlı Spectral Flux'ı hesaplar."""
        n = x.size
        window, edges, norm, flux_lo, flux_hi, flux_weights = self._window_for(n, rate)
        mag = np.abs(np.fft.rfft(x * window))
        power = mag * mag
        band_rms = np.sqrt(np.array([2.0 * power[lo:hi].sum() / norm for lo, hi in edges]))

        # Log-sıkıştırılmış yarı-doğrultulmuş Spectral Flux (Bello 2005 / Dixon 2006).
        amp = mag[flux_lo:flux_hi] * math.sqrt(2.0 / norm)
        spec_log = np.log1p(20.0 * amp)
        if self._prev_spec is None or self._prev_spec.shape != spec_log.shape:
            flux = float(np.dot(spec_log, flux_weights))
        else:
            flux = float(np.dot(np.maximum(spec_log - self._prev_spec, 0.0), flux_weights))
        self._prev_spec = spec_log
        return band_rms, flux

    def _band_rms(self, x: np.ndarray, rate: int) -> np.ndarray:
        """Bas, mid, tiz ve ardından spektrum bantlarının RMS değerleri (tek FFT)."""
        band_rms, _ = self._analyze_spectrum(x, rate)
        return band_rms

    def _window_for(self, n: int, rate: int):
        key = (n, int(rate))
        cached = self._window_cache.get(key)
        if cached is None:
            window = np.hanning(n).astype(np.float32)
            freqs = np.fft.rfftfreq(n, 1.0 / rate)
            edges = []
            # Pes spektrum bantları FFT çözünürlüğünden (~43 Hz) dardır; en yakın üst kutuyu paylaşırlar.
            limits = np.geomspace(*config.AUDIO_SPECTRUM_RANGE, config.AUDIO_SPECTRUM_BANDS + 1)
            for low, high in (*config.AUDIO_BANDS, *zip(limits[:-1], limits[1:])):
                lo = int(np.searchsorted(freqs, low, side="left"))
                hi = int(np.searchsorted(freqs, high, side="left"))
                edges.append((lo, max(hi, lo + 1)))
            # Spectral Flux bandı: 20-2000 Hz (bas kutuları 2x ağırlıklı).
            flux_lo, bass_hi = edges[0]
            flux_hi = edges[1][1]
            weights = np.ones(max(flux_hi - flux_lo, 1), dtype=np.float64)
            weights[: max(bass_hi - flux_lo, 0)] = 2.0
            weights /= float(weights.sum())
            cached = self._window_cache[key] = (
                window, edges, n * float(np.sum(window ** 2)), flux_lo, flux_hi, weights,
            )
        return cached

    def _detect_beat(self, bass: float, level: float, flux: float, duration: float) -> bool:
        """Adaptif Spectral Flux (mu + 1.5*sigma) vuruş algılama: sürekli bası eler, keskin atakları yakalar."""
        recent = self._flux_recent
        if self._flux_recent_seconds > 0.0:
            mean = sum(v * d for d, v in recent) / self._flux_recent_seconds
            var = sum(d * (v - mean) ** 2 for d, v in recent) / self._flux_recent_seconds
            std = math.sqrt(max(var, 0.0))
        else:
            mean = std = 0.0
        threshold = max(mean + 1.5 * std, config.AUDIO_BEAT_RATIO * mean, 0.035)
        has_energy = bass > config.AUDIO_BEAT_MIN or level > config.AUDIO_BEAT_MIN
        beat = (
            has_energy
            and flux > threshold
            and self._clock - self._last_beat >= config.AUDIO_BEAT_COOLDOWN
        )
        if beat:
            self._last_beat = self._clock
            self._beat_id += 1
        recent.append((duration, float(flux)))
        self._flux_recent_seconds += duration
        while self._flux_recent_seconds - recent[0][0] >= config.AUDIO_BEAT_HISTORY:
            self._flux_recent_seconds -= recent.popleft()[0]
        return beat
