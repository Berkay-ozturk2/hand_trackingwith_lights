# Kamera: El Hareketiyle Sanal Ortam Işığı

Kameradan el hareketlerini algılayıp **görüntüdeki** ışık atmosferini değiştiren modüler bir Python uygulaması. Gerçek ışıklar kontrol edilmez, yalnızca kamera görüntüsü işlenir.

## Ortam

- Python 3.11 sanal ortamı: `.venv/Scripts/python.exe`; bu klasörde yoksa üst klasördeki `../.venv/Scripts/python.exe`
- Paketler: `opencv-contrib-python` (MediaPipe ile birlikte gelir, `opencv-python` ayrıca kurulmaz), `mediapipe==0.10.21` (0.10.14 PyPI'dan kaldırıldı), `numpy<2`; doğrudan bağımlılıklar `requirements.txt`, test araçları `requirements-dev.txt` içinde

## Mimari

Her sorumluluk ayrı modülde tutulur:

| Modül | Sorumluluk |
|---|---|
| `main.py` | Kamera döngüsü, komut satırı ve klavye/mod yönetimi |
| `cli.py` | Komut satırı argümanları; `config`ten önce okunur, çözünürlük ölçekli sabitleri belirler |
| `kamera_baslatici.pyw`, `Kamera Baslat.bat` | Terminalsiz başlatıcı; depo dışındaki kök klasörde yalnızca bunları çağıran yönlendiriciler vardır |
| `hud.py` | Önizleme çizimleri: durum kapsülü, alt kısayol şeridi, yardım penceresi, bölge ve debug göstergeleri |
| `detector.py` | El ve segmentasyon algılama |
| `lighting.py` | Sanal ışık motoru |
| `effects/` | Görsel efektler paketi; `from effects import ...` ile kullanılır |
| `effects/common.py` | Ortak sabitler ve yardımcılar (tema rengi, neon çizim, parlama sprite'ı) |
| `effects/butterfly.py` | Kristal kelebek sürüsü: fasetli prizma kanatlar, kadrajda kalıcı dolaşma |
| `effects/particles.py` | Parçacık temaları: ateşböceği, köz, kar tanesi (`P`) |
| `effects/crystals.py` | Kristal sürüsü, hortum ve iki el arası köprü |
| `effects/orb.py` | Işık Paslaşma durumları: top, portal, kuyruk, kelebekler, kristal sürüsü ve hortum arasındaki geçişler |
| `effects/plasma_arc.py` | İki el arasında titreşen fraktal plazma arkı (`Q`) |
| `effects/light_paint.py` | Işıkla çizim: işaret parmağıyla havada neon izler (`W`) |
| `effects/audio_mapper.py` | Sese tepki veren ışık eşlemesi |
| `effects/audio_wave.py` | Önizlemenin sol altındaki neon ses dalgası (`M` ile ses açıkken) |
| `effects/back_aura.py` | Kişinin arkasında kalan ses tepkili hale, yay spektrumu ve neon dalga |
| `colorwheel.py` | RGB renk tekeri (renk hesabı ve görseli) |
| `regionbar.py` | Bölge düzenleme çubuğu: güç, şekil, taşıma, boyut, sil (düğme yerleşimi, isabet testi, çizim) |
| `audio.py` | Mikrofon analizi: seviye, Bas/Mid/Tiz bantları, bas vuruşu (sounddevice) |
| `recorder.py` | Gerçek MediaPipe landmark kaydı (JSON) ve kayıttan oynatma |
| `presets.py` | Sahne presetleri: `F1-F5` yükler, `Shift+F1-F5` kaydeder (`presets/slot_N.json`), tuş çözümü |
| `virtual_cam.py` | Sanal kamera çıkışı |
| `config.py` | Ayarlar |

## Performans ve Görüntü Kuralı

- 1280x720 çözünürlükte minimum 25-30 FPS hedeflenir.
- `cv2.putText` Türkçe karakterleri (`ş, ğ, ü, ö, ç, ı`) `???` olarak bozar. Kamera üzerindeki tüm HUD yazılarında yalnızca İngilizce/ASCII karakter kullan (`Isiklar Kapali`, `Dogal Isik` gibi). Ayrı yardım penceresi bunun dışındadır: Pillow ve Segoe UI ile, emojili çizilir.

## Testler

- Kamera ve mikrofon açmadan çalışır: sanal ortamın Python'u ile `python -m pytest` (pytest yoksa önce `pip install -r requirements-dev.txt`); süre testleri hariç: `python -m pytest -m "not perf"`
- `tests/` altında hareket sınıflandırma, durum makinesi (örnek kayıtla uçtan uca), landmark kaydı, efekt katmanları, bölge düzenleme, presetler, arayüz, komut satırı ve başlatıcı testleri var; dosya dosya kapsam `README.md` içindedir.
- Süre testleri (`perf`, 1280x720 p95): `test_performance.py` ışık motoru (33 ms), `test_perf_layers.py` katmanlar (8 ms) ve birleşik kare (33 ms), ayrıca `test_fixes.py`, `test_tornado_bridge.py` ve `test_butterflies.py` içinde kristal ve kelebek çizimi. Eşikler gevşetilmez.
- Örnek kayıt: `recordings/hand_session_20261215_205331.json`; yeni kayıtlar `.gitignore` ile repo dışında tutulur.
- Kod değişikliği, testler geçince biter.
- `main.py` kamerayı açıp `cv2.imshow` ile sonsuz döngüye girer; doğrulama için çalıştırılmaz.

## Opus 5.6 Çalışma Kuralları

- Değişen modülün testleri bir kez, tüm test paketi yalnızca işin sonunda bir kez çalıştırılır. İstenmedikçe benchmark veya eski/yeni kıyaslaması yapılmaz.
- Kapsam dışında fark edilen hata ve iyileştirmeler düzenlenmez, yalnızca yanıtın sonunda listelenir.
- Harici inceleme ve bot önerileri uygulanmadan önce kod tabanında bağımsız olarak doğrulanır.
- Çok adımlı işlerde ilk düzenlemeden önce 2-3 cümlelik plan verilir.

## Güncel Bilgi

Kütüphane sürümü, MediaPipe/OpenCV kurulumu veya OBS/pyvirtualcam sürücüsü gibi değişebilen bilgiler resmi kaynaktan doğrulanır. Yerelde kuruluysa `research_with_gemini` MCP aracı da kullanılabilir.
