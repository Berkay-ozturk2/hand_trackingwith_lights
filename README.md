# Hand Tracking with Lights

Kameradan el hareketlerini algılayıp **görüntüdeki** ışık atmosferini değiştiren modüler bir Python uygulaması. Gerçek ışıklar kontrol edilmez; yalnızca kamera görüntüsü işlenir. MediaPipe ile el ve kişi segmentasyonu yapılır, OpenCV ile sanal ışık efektleri çizilir ve sonuç istenirse sanal kamera olarak (OBS, Zoom, Teams vb.) yayınlanabilir.

## Özellikler

- El hareketi kombinasyonlarıyla ışık modu, renk ve bölge kontrolü
- Görüntü üzerinde tanımlanan ışık bölgeleri (ekleme, seçme, silme, geri alma); arka plan kendi ışığını korur, her bölge ondan bağımsız ayarlanır
- Dikdörtgen veya eliptik bölgeler; elle ya da önizlemede fareyle (sürükleme, köşe, kenar, tekerlek) ve ok tuşlarıyla taşıma, en ve boyu ayrı ayrı boyutlandırma
- RGB renk tekeri ile renk seçimi
- Çift renkli kenar ışığı: kişinin sol ve sağ kenarı ayrı tonda aydınlanır
- Portre modu: kişi net kalırken arka plan bulanıklaşır (hafif / güçlü)
- Mikrofona tepki veren ışıklar (seviye, Bas/Mid/Tiz bantları, bas vuruşu)
- "Işık Paslaşma" (orb) modu: ışık kürelerini atma, tutma, portal
- Kişinin arkasında kalan ses tepkili hale, yay spektrumu ve tam genişlikte neon dalga
- Işık Paslaşma modunda iki elin kelebek hareketiyle doğan, kadrajda kalıcı dolaşan kristal kelebekler; parmak şıklatınca prizma parçalarına ayrılırlar. Aynı hareket seçilen temaya göre ateşböceği, köz veya kar da çıkarır
- İki el arasında, mesafeye ve bas vuruşlarına tepki veren plazma arkı; yüzü ve elleri de aydınlatır
- Işıkla çizim: işaret parmağıyla havada sönen veya kalıcı neon izler
- MediaPipe landmark kaydı (JSON) ve kayıttan oynatma
- Sahne presetleri: bütün ışık, bölge, görsel ve ses ayarları 5 yuvaya kaydedilir, tek tuşla yüklenir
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
python main.py --preset 2      # 2. yuvadaki sahneyle başla (1-5)
python main.py --camera 1                          # ikinci kamera
python main.py --resolution 1080p                  # 1920x1080 çıktı (varsayılan 720p)
python main.py --audio --audio-source MIC          # ses tepkili ışık açık, kaynak mikrofon (SYS: sistem sesi)
python main.py --headless      # pencere açmadan çalış (sanal kamera otomatik açılır)
```

**Terminalsiz:** `Kamera Baslat.bat` (veya `kamera_baslatici.pyw`) kamera, çözünürlük, ses kaynağı ve sahne seçilen küçük bir pencere açar. Python'u önce bu klasördeki `.venv` içinde, yoksa bir üst klasördeki `.venv` içinde arar. Son seçimler `launcher_prefs.json`, uygulama çıktısı `kamera_baslatici.log` dosyasında yerelde kalır.

Argümanlar birlikte kullanılabilir. `--audio`, presette ses kapalı olsa da sesi açar.

Aynı ayarlar `KAMERA_CAMERA_INDEX`, `KAMERA_WIDTH`, `KAMERA_HEIGHT` ve `KAMERA_AUDIO_SOURCE` ortam değişkenleriyle de verilebilir; komut satırı önceliklidir, geçersiz değerler yok sayılır.

### Klavye kısayolları

Aktif modun sık kullanılan kısayolları önizlemede kamera görüntüsünün altındaki şeritte gruplar hâlinde görünür; açık özellikler vurgulanır. Bölge tuşları yalnızca bölge varken, `B`, `D`, `Q` ve `W` yalnızca açıkken şeride eklenir; tüm tuşlar aşağıda ve yardım penceresindedir (`K`). Şerit sanal kameraya gitmez.

| Tuş | İşlev |
|---|---|
| `N` | Aydınlatma: seçili bölgenin, yoksa sahnenin sıradaki ışık modu |
| `+` / `-` | Aydınlatma: seçili bölgenin, yoksa sahnenin parlaklığı (%10 adım) |
| `L` | Aydınlatma: kilit; Işık Paslaşma: topu tut/bırak |
| `0` | Arka planı düzenle (`BG`): mod, renk ve parlaklık yalnızca bölgelerin dışındaki ışığı değiştirir |
| `1-9` | O numaralı bölgeyi düzenle |
| `Tab` | Sıradaki hedef: arka plan, bölge 1, bölge 2, ..., arka plan |
| `←` `→` `↑` `↓` | Aydınlatma: seçili bölgeyi kaydır (720p'de 24 piksel adım; kilitliyken de çalışır) |
| `Shift` + `→` / `←` | Aydınlatma: seçili bölgenin genişliğini merkezinden artır / azalt |
| `Shift` + `↑` / `↓` | Aydınlatma: seçili bölgenin yüksekliğini merkezinden artır / azalt |
| `Z` | Seçili bölgeyi sil (arka plan seçiliyken bir şey silmez) |
| `R` | Tüm bölgeleri sil |
| `U` | Son bölge/ışık işlemini geri al; ışıkla çizim açıkken önce son çizgiyi siler |
| `O` | Işıkları kapat/aç |
| `V` | Sanal kamera aç/kapat |
| `E` | Kişi arkası ses katmanı: kapalı / hale / spektrum / neon dalga (`M` ile sese tepki verir) |
| `P` | Işık Paslaşma: kelebek hareketinin teması: kristal kelebek / ateşböceği / köz / kar |
| `Q` | İki el arası plazma arkı aç/kapat. Işık Paslaşma'da iki elin kıskacı 0,35 sn tutulunca da açılır, 0,35 sn yumrukla kapanır |
| `W` | Aydınlatma: ışıkla çizim: kapalı / sönen izler (FADE) / kalıcı izler (HOLD). İşaret parmağı çizer, başka poz kalemi kaldırır; açıkken parmak parlaklığı, renk tekerini ve bölgeleri etkilemez |
| `F` | Arka plan bulanıklığı: kapalı / hafif / güçlü |
| `G` | Çift renkli kenar ışığı aç/kapat (açılışta açık) |
| `T` | Işık Paslaşma modu |
| `C` | Işık Paslaşma: top rengi / kristal ve kelebek teması |
| `X` | Işık Paslaşma: topu, kelebekleri, plazma arkını ve ekranda kalan ışık çizimlerini kaldır; Aydınlatma: ışıkla çizim açıkken bütün izleri sil |
| `M` | Sese tepkili ışık aç/kapat |
| `A` | Ses stili (`M` açıkken) |
| `S` | Ses kaynağı: sistem sesi / mikrofon (`M` açıkken) |
| `H` | Durum kapsülünü, ses dalgasını ve alt kısayol şeridini gizle |
| `D` | El iskeleti, poz etiketi ve eşik göstergesi (parmak şıklatma değerleri dahil) |
| `K` / `?` | Yardımı (emojili el hareketleri ve tuşlar) ayrı bir pencerede açar/kapatır; pencere taşınabilir ve boyutlandırılabilir, `X` düğmesiyle de kapanır |
| `B` | Landmark kaydı |
| `F1`-`F5` | O yuvadaki sahne presetini yükle (`U` ile geri alınır; kilitliyken de çalışır) |
| `Shift` + `F1`-`F5` | Şu anki sahneyi o yuvaya kaydet (eskisinin üzerine yazar) |
| `Enter` / `ESC` | Bölge taşınırken veya boyutlandırılırken: onayla |
| `ESC` | Çıkış |

### Bölgeleri düzenleme

Sahnenin kendi ışığı bölge çizilince de bütün arka planda kalır; bölge yalnızca kendi alanında onun yerine geçer. Kapatılan veya silinen bölgenin yerinde yine arka plan ışığı görünür.

`N`, `+/-`, renk tekeri, zafer işareti ve parmakla parlaklık tek bir hedefi değiştirir. Hedef durum kapsülünde yazar: `BG | Cinema Night | 80%` (arka plan) veya `Reg #1 | RGB | 46%` (bölge). Yeni çizilen bölge kendiliğinden seçilir. Arka plana dönmek için `0` tuşuna bas, önizlemede boş bir yere tıkla veya düzenleme açıkken işaret parmağını boşlukta 0,6 sn sabit tut.

İşaret parmağını bir bölgede 0,6 sn sabit tutunca düzenleme çubuğu açılır. Parmağı bir düğmede kısa süre bekletmek onu çalıştırır. Çubuk kutunun dışında, üstünde (yer yoksa altında) durur:

| Düğme | İşlev |
|---|---|
| Güç | Bölgenin ışığını aç/kapat |
| Şekil | Dikdörtgen / elips |
| Taşıma (`MOVE`) | Bölgeyi bir ele bağlar: yalnızca yeri değişir, ikinci el girse de boyutu aynı kalır |
| Boyut (`RESIZE`) | İki elin arası boyutu değiştirir, merkez yerinde kalır: yatay açmak genişliği, dikey açmak yüksekliği, çapraz açmak ikisini birden büyütür, yaklaştırmak küçültür. Bir el görünmezse kutu olduğu gibi bekler. Yüksekliği küçültmek için ellerden biri yukarıda, biri aşağıda başlanır |
| X | Bölgeyi sil |

Taşıma ve boyut modları el 0,6 sn sabit kalınca, yumrukla, `Enter` veya `ESC` ile onaylanır; 3 sn hiç el görünmezse kendiliğinden biter. Mod açıkken kutuyu fareyle sürüklemek de yalnızca o işi yapar: `MOVE` yalnızca taşır, `RESIZE` yalnızca merkezinden boyutlandırır.

Merkezden boyutlandırırken (`RESIZE`, tekerlek, `Shift` + oklar) kutu en yakın kare kenarına dayanınca büyümesi durur, yana kaymaz. Daha da büyütmek için önce taşı veya karşı kenar tutamağını çek.

**Fareyle:** Önizleme penceresinde bölgeye tıklamak onu seçer, boş yere tıklamak arka planı seçer. HUD gizliyken ve Işık Paslaşma modunda çalışmaz. Bütün bu işlemler `U` ile geri alınır.

| Fare | İşlev |
|---|---|
| Bölgenin içinden sürükleme | Taşır |
| Sol / sağ kenar tutamağı | Yalnızca genişlik (seçili bölgede) |
| Üst / alt kenar tutamağı | Yalnızca yükseklik (seçili bölgede) |
| Köşe | En ve boy serbest; `Shift` basılıyken oran korunur |
| Tekerlek (imleç seçili bölgede) | Merkezden orantılı büyütme/küçültme |
| `Shift` + tekerlek | Yalnızca genişlik |
| `Ctrl` + tekerlek | Yalnızca yükseklik |

### Sahne presetleri

Preset şunları saklar: ışık modu, özel renk, parlaklık, ışıkların kapalı olması, bütün bölgeler (yer, şekil, renk, parlaklık), arka plan bulanıklığı, kişi arkası katman, çift renkli kenar ışığı, parçacık teması, sesin açık olması ve ses stili. Kilit, sanal kamera, Işık Paslaşma modu, ses kaynağı, plazma arkı ve ışıkla çizim presete girmez.

Dosyalar `presets/slot_1.json` .. `slot_5.json` olarak yerelde kalır ve repoya eklenmez. Bölge konumları kare boyutuna oranla yazılır, bu yüzden çözünürlük değişince de doğru yere oturur.

## Proje yapısı

| Dosya | Sorumluluk |
|---|---|
| `main.py` | Kamera döngüsü, komut satırı ve klavye/mod yönetimi |
| `cli.py` | Komut satırı argümanları; `config`ten önce okunur, çözünürlük ölçekli sabitleri belirler |
| `kamera_baslatici.pyw`, `Kamera Baslat.bat` | Terminalsiz başlatıcı penceresi ve onu açan komut dosyası (`kamera.ico` simgesi) |
| `hud.py` | Önizleme çizimleri: durum kapsülü, alt kısayol şeridi, yardım penceresi, bölge ve debug göstergeleri |
| `detector.py` | El ve segmentasyon algılama, hareket durum makinesi |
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
| `regionbar.py` | Bölge düzenleme çubuğu: güç, şekil, taşıma, boyut, sil |
| `audio.py` | Mikrofon analizi |
| `recorder.py` | Landmark kaydı (JSON) ve kayıttan oynatma |
| `presets.py` | Sahne presetleri: `F1-F5` yükler, `Shift+F1-F5` kaydeder (`presets/slot_N.json`), tuş çözümü |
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
| `tests/test_state_machine.py` | Hareket durum makinesi: örnek kayıtla uçtan uca, kilit, Işık Paslaşma modu, klavyeyle mod ve parlaklık |
| `tests/test_recorder.py` | Landmark kaydı: dosya biçimi, kaydet/oku, kayıttan oynatma |
| `tests/test_performance.py` | Işık motoru: 1280x720 karede p95 < 33 ms (her mod, spot, düşük ışık) |
| `tests/test_perf_layers.py` | Katman süreleri (p95): bulanıklık ve çift kenar ışığı, kişi arkası katman, parçacıklar, plazma arkı, ışıkla çizim, birleşik ağır kare |
| `tests/test_fixes.py` | Kristal sürüsü ses-fizik senkronu ve beat_id, bokeh/ROI ve çizim süresi (p95 < 2.5 ms), portal ışığı, fener/hover, ses RMS sıfırlama, HUD taşması |
| `tests/test_tornado_bridge.py` | İki elli kristal hortumu: taban eli, huni/köprü biçimi, el devri, katman tamponu ve çizim süresi (p95 < 2.6 ms) |
| `tests/test_runtime_safety.py` | Top ve çevre ışığının aynı karede olması, kayıt/ses eşzamanlılığı, HUD ve yardım panelinin kareye sığması, aynasız görüntüde avuç yönü |
| `tests/test_portrait.py` | Çift renkli kenar ışığı, arka plan bulanıklığı, `F`/`G` kısayolları |
| `tests/test_back_aura.py` | 16 bantlı ses spektrumu, kişi arkası hale/spektrum/dalga (kişiye sızmama, fenerle sönme, vuruş halkası, güvenli durumlar), `E` kısayolu |
| `tests/test_butterflies.py` | Kristal kelebekler (iki modda poz, kalıcı dolaşma, çizim), parmak şıklatma algılama, şıklatmayla kristal sürüsüne, hortuma ve topa geçiş, çizim süresi (p95 < 2.6 ms) |
| `tests/test_particles.py` | Parçacık temaları (doğma, çizim, yön, tema geçişi), `P` kısayolu ve bildirimi |
| `tests/test_plasma_arc.py` | Plazma arkı (iki el koşulu, mesafe, kopma, vuruş çatalları, çevre ışığı), kıskaç/yumruk/`Q`/`X` ile açma kapama, LIGHTING'de bölge çiziminin korunması |
| `tests/test_region_edit.py` | Eliptik bölge maskesi ve katman güncelleme, kutunun dışındaki beş düğmeli çubuk, ayrı `MOVE` ve `RESIZE` modları, kilitli merkez, elle, fareyle, tekerlekle ve ok tuşlarıyla taşıma, en ve boyu ayrı boyutlandırma, geri alma |
| `tests/test_region_targets.py` | Arka plan ışığının bölge varken korunması, arka plan ve bölge ayarlarının bağımsızlığı, hedef seçimi (`0`, `1-9`, `Tab`, fare, el), kapsüldeki hedef yazısı |
| `tests/test_presets.py` | Sahne presetleri: 720p'den 1080p'ye taşıma, boş/bozuk/desteklenmeyen dosya, geri alma, `F1-F5` tuş çözümü, `--preset` |
| `tests/test_cli_and_launcher.py` | Komut satırı, `KAMERA_*` ortam değişkenleri ve 1080p ölçekleme, başlatıcının komutu , sanal ortam araması ve tercihleri |
| `tests/test_help_window.py` | Yardım penceresi (Pillow çizimi, emojiler, taşma, yedek çizim) ve pencerelerin ekran ölçeğine göre açılış boyutu |
| `tests/test_light_paint.py` | Işıkla çizim (kalem, sönme, kalıcı izler, geri alma, sınırlar, yalnızca kendi kutusunu çizme), çizerken parlaklık ve bölgelerin korunması, `W`/`X`/`U` tuşları |
| `tests/test_audio_wave.py` | Neon ses dalgası (yalnızca kendi kutusunu çizme, sessizlik, seviye ve vuruş tepkisi), debug yazısında aygıt adı |
| `tests/test_shortcut_bar.py` | Alt kısayol şeridi (kameraya sıfır örtüşme, taşma, gruplar, duruma göre etiket ve renkler), `N` ve `+/-` tuşları, sağ yardım paneli, ayrı yardım penceresi, sanal kameraya giden kare boyutu |

Performans testleri makineye bağlıdır; `python -m pytest -m "not perf"` ile dışarıda bırakılır veya yavaş bir makinede `SKIP_PERF=1` ile atlanabilir, sınırlar `PERF_P95_MS` (kare, 33 ms) ve `PERF_LAYER_P95_MS` (tek katman, 8 ms) ile değiştirilebilir.
