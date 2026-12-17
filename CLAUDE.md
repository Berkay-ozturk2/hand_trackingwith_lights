# Kamera: El Hareketiyle Sanal Ortam Işığı

Kameradan el hareketlerini algılayıp **görüntüdeki** ışık atmosferini değiştiren modüler bir Python uygulaması. Gerçek ışıklar kontrol edilmez, yalnızca kamera görüntüsü işlenir.

## Ortam

- Python 3.11 sanal ortamı, proje kökünde: `.venv/Scripts/python.exe`
- Paketler: `opencv-contrib-python` (MediaPipe ile birlikte gelir, `opencv-python` ayrıca kurulmaz), `mediapipe==0.10.21` (0.10.14 PyPI'dan kaldırıldı), `numpy<2`; doğrudan bağımlılıklar `requirements.txt`, test araçları `requirements-dev.txt` içinde

## Mimari

Her sorumluluk ayrı modülde tutulur:

| Modül | Sorumluluk |
|---|---|
| `main.py` | Kamera döngüsü |
| `detector.py` | El ve segmentasyon algılama |
| `lighting.py` | Sanal ışık motoru |
| `effects.py` | Işık küreleri (Işık Paslaşma), kelebek parçacıkları ve sese tepki veren ışık eşlemesi |
| `colorwheel.py` | RGB renk tekeri (renk hesabı ve görseli) |
| `regionbar.py` | Bölge düzenleme çubuğu (düğme yerleşimi, isabet testi, çizim) |
| `audio.py` | Mikrofon analizi: seviye, Bas/Mid/Tiz bantları, bas vuruşu (sounddevice) |
| `recorder.py` | Gerçek MediaPipe landmark kaydı (JSON) ve kayıttan oynatma |
| `virtual_cam.py` | Sanal kamera çıkışı |
| `config.py` | Ayarlar |

## Performans ve Görüntü Kuralı

- 1280x720 çözünürlükte minimum 25-30 FPS hedeflenir.
- `cv2.putText` Türkçe karakterleri (`ş, ğ, ü, ö, ç, ı`) `???` olarak bozar. Kamera üzerindeki tüm HUD yazılarında yalnızca İngilizce/ASCII karakter kullan (`Isiklar Kapali`, `Dogal Isik` gibi).

## Testler

- Kamera ve mikrofon açmadan çalışır: `python -m pytest`
- `tests/` altında hareket sınıflandırma, durum makinesi (örnek kayıtla uçtan uca), landmark kaydı ve ışık motoru performansı (1280x720, p95 < 33 ms) testleri var.
- Örnek kayıt: `recordings/hand_session_20261215_205331.json`; yeni kayıtlar `.gitignore` ile repo dışında tutulur.
- Her kod değişikliğinden sonra testleri çalıştır.

## Araştırma Kuralı (Gemini Delegasyonu)

Güncel kütüphane sürümleri, MediaPipe/OpenCV kurulum hataları, OBS/pyvirtualcam sürücü gereksinimleri veya gelişmiş görüntü işleme teknikleri gerektiğinde tahmin yürütme; önce `research_with_gemini` MCP aracını çağır. Bu araç yalnızca yerelde kuruludur (`gemini_mcp.py` ve `.mcp.json` repoda tutulmaz); yoksa bu adımı atla.
