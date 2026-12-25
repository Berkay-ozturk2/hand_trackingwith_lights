# Hand Tracking with Lights

Kameradan el hareketlerini algılayıp **görüntüdeki** ışık atmosferini değiştiren modüler bir Python uygulaması. Gerçek ışıklar kontrol edilmez; yalnızca kamera görüntüsü işlenir. MediaPipe ile el ve kişi segmentasyonu yapılır, OpenCV ile sanal ışık efektleri çizilir ve sonuç istenirse sanal kamera olarak (OBS, Zoom, Teams vb.) yayınlanabilir.

## Özellikler

- El hareketi kombinasyonlarıyla ışık modu, renk ve bölge kontrolü
- Görüntü üzerinde tanımlanan ışık bölgeleri (ekleme, seçme, silme, geri alma)
- RGB renk tekeri ile renk seçimi
- Mikrofona tepki veren ışıklar (seviye, Bas/Mid/Tiz bantları, bas vuruşu)
- "Işık Paslaşma" (orb) modu: ışık kürelerini atma, tutma, portal
- MediaPipe landmark kaydı (JSON) ve kayıttan oynatma
- Sanal kamera çıkışı (pyvirtualcam)

## Gereksinimler

- Windows
- Python 3.11
- Webcam
- Sanal kamera için: OBS Virtual Camera (veya pyvirtualcam'in desteklediği başka bir sürücü)

## Kurulum

```bash
git clone https://github.com/Berkay-ozturk2/hand_trackingwith_lights.git
cd hand_trackingwith_lights
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` yalnızca uygulamanın doğrudan kullandığı paketleri sabitler; MediaPipe'ın kendi bağımlılıkları (jax, matplotlib, scipy vb.) otomatik kurulur.

## Çalıştırma

```bash
python main.py                 # önizleme penceresiyle başlat
python main.py --virtual-cam   # açılışta sanal kamera yayınını başlat
python main.py --orb           # Işık Paslaşma modu açık başla
python main.py --headless      # pencere açmadan çalış (sanal kamera otomatik açılır)
```

### Klavye kısayolları

| Tuş | İşlev |
|---|---|
| `L` | Aydınlatma: kilit; Işık Paslaşma: topu tut/bırak |
| `Tab` / `1-9` | Bölge seç |
| `Z` | Seçili bölgeyi sil |
| `R` | Tüm bölgeleri sil |
| `U` | Son bölge/ışık işlemini geri al |
| `O` | Işıkları kapat/aç |
| `V` | Sanal kamera aç/kapat |
| `T` | Işık Paslaşma modu |
| `C` | Işık Paslaşma: top rengi / kristal teması |
| `X` | Işık Paslaşma: topu kaldır |
| `M` | Sese tepkili ışık aç/kapat |
| `A` | Ses stili (`M` açıkken) |
| `S` | Ses kaynağı: sistem sesi / mikrofon (`M` açıkken) |
| `H` | Durum kapsülünü gizle |
| `D` | El iskeleti, poz etiketi ve eşik göstergesi |
| `K` / `?` | Yardım paneli |
| `B` | Landmark kaydı |
| `ESC` | Çıkış |

## Proje yapısı

| Dosya | Sorumluluk |
|---|---|
| `main.py` | Kamera döngüsü |
| `detector.py` | El ve segmentasyon algılama, hareket durum makinesi |
| `lighting.py` | Sanal ışık motoru |
| `effects.py` | Işık küreleri, parçacıklar ve sese tepki veren efektler |
| `colorwheel.py` | RGB renk tekeri (renk hesabı ve görseli) |
| `regionbar.py` | Bölge düzenleme çubuğu |
| `audio.py` | Mikrofon analizi |
| `recorder.py` | Landmark kaydı (JSON) ve kayıttan oynatma |
| `virtual_cam.py` | Sanal kamera çıkışı |
| `config.py` | Ayarlar |
| `recordings/` | Örnek landmark kaydı (`B` tuşuyla alınan yeni kayıtlar repoya eklenmez) |
| `tests/` | Kamerasız (headless) testler |

## Testler

Testler kamera, mikrofon veya pencere açmaz; örnek kayıt ve sentetik karelerle çalışır.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

| Test dosyası | Kapsam |
|---|---|
| `tests/test_gestures.py` | Tek ve iki el hareket sınıflandırması |
| `tests/test_state_machine.py` | Hareket durum makinesi: örnek kayıtla uçtan uca, kilit, Işık Paslaşma modu |
| `tests/test_recorder.py` | Landmark kaydı: dosya biçimi, kaydet/oku, kayıttan oynatma |
| `tests/test_performance.py` | Işık motoru: 1280x720 karede p95 < 33 ms (her mod, spot, düşük ışık) |
| `tests/test_fixes.py` | Kristal sürüsü ses-fizik senkronu ve beat_id, bokeh/ROI ve çizim süresi (p95 < 2.5 ms), portal ışığı, fener/hover, ses RMS sıfırlama, HUD taşması |
| `tests/test_tornado_bridge.py` | İki elli kristal hortumu: taban eli, huni/köprü biçimi, el devri, katman tamponu ve çizim süresi (p95 < 2.6 ms) |
| `tests/test_runtime_safety.py` | Top ve çevre ışığının aynı karede olması, kayıt/ses eşzamanlılığı, HUD ve yardım panelinin kareye sığması, aynasız görüntüde avuç yönü |

Performans testleri makineye bağlıdır; `python -m pytest -m "not perf"` ile dışarıda bırakılır veya yavaş bir makinede `SKIP_PERF=1` ile atlanabilir, sınır `PERF_P95_MS` ile değiştirilebilir.
