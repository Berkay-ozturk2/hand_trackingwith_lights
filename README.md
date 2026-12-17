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
| `L` | Kilit |
| `Tab` / `1-9` | Bölge seç |
| `Z` | Seçili bölgeyi sil |
| `R` | Tüm bölgeleri sil |
| `V` | Sanal kamera aç/kapat |
| `T` | Işık Paslaşma modu |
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
| `gemini_mcp.py` | Geliştirme sırasında kullanılan Gemini araştırma aracı (MCP sunucusu; uygulamanın çalışması için gerekmez) |
| `recordings/` | Örnek landmark kayıtları |

> `gemini_mcp.py` çalıştırılacaksa API anahtarı `GEMINI_API_KEY` ortam değişkeninden okunur; anahtarı asla repoya eklemeyin.
