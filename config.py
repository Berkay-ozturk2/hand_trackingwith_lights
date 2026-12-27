"""Uygulama ayarları."""

import os
from dataclasses import dataclass


def _env_int(name, default, minimum):
    """Ortam değişkenindeki tam sayı; yoksa ya da geçersizse default."""
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value >= minimum else default


# Kamera. KAMERA_* ortam değişkenleri (main.py argümanları da bunları kullanır) buradaki değerleri ezer.
CAMERA_INDEX = _env_int("KAMERA_CAMERA_INDEX", 0, 0)
# Çıktı çözünürlüğü. Kamera daha küçük kare verirse büyütülür (açılışta yazılır).
FRAME_WIDTH = _env_int("KAMERA_WIDTH", 1280, 320)  # 1080p için 1920 x 1080 (--resolution 1080p)
FRAME_HEIGHT = _env_int("KAMERA_HEIGHT", 720, 180)
UI_SCALE = FRAME_HEIGHT / 720  # piksel cinsinden ayarlar 720p'ye göre yazılıp bununla ölçeklenir
DETECT_WIDTH = 960  # el algılamaya giden küçültülmüş kopyanın genişliği
MIRROR = True

# Sanal kamera (Discord, Zoom, Meet, OBS)
VIRTUAL_CAM_ENABLED = False  # True: --virtual-cam vermeden de açılışta yayınlar
VIRTUAL_CAM_FPS = 30
VIRTUAL_CAM_MIRROR = False  # yayın ayna olmasın; önizleme MIRROR ayarına uyar

# MediaPipe Hands ve görüntü işleme arka ucu ("legacy": mp.solutions | "tasks": MediaPipe Tasks API)
VISION_BACKENDS = ("legacy", "tasks")
VISION_BACKEND = os.environ.get("KAMERA_VISION_BACKEND", "legacy").lower()
if VISION_BACKEND not in VISION_BACKENDS:
    VISION_BACKEND = "legacy"
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
HAND_LANDMARKER_MODEL = os.path.join(MODELS_DIR, "hand_landmarker.task")
SELFIE_SEGMENTER_MODEL = os.path.join(MODELS_DIR, "selfie_segmenter_landscape.tflite")
SEGMENTER_BACKENDS = ("auto", "mediapipe", "rvm")
SEGMENTER_BACKEND = os.environ.get("KAMERA_SEGMENTER", "auto").lower()
if SEGMENTER_BACKEND not in SEGMENTER_BACKENDS:
    SEGMENTER_BACKEND = "auto"
RVM_MODEL = os.path.join(MODELS_DIR, "rvm_mobilenetv3_fp32.onnx")
RVM_DOWNSAMPLE_RATIO = 0.75  # 1/4 kare (320x180) için iç RVM ölçeği; saç kenarları keskin ve hızlı

MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7
MAX_NUM_HANDS = 2
HAND_MODEL_COMPLEXITY = 1  # 0: hızlı; 1: parmak ayrımı daha keskin (ayrı iş parçacığında çalışır)

# El köşeleri ve işaret ucu yumuşatma (yeni değerin ağırlığı)
EMA_POINTER = 0.5

# Parmak açıklık eşikleri (bilek-orta parmak kökü mesafesine oranla)
FINGER_EXTEND_MARGIN = 0.15
THUMB_EXTEND_MARGIN = 0.10
THUMB_MIN_SPREAD = 0.50
# Komşu parmak uçları (8-12, 12-16, 16-20) arası ortalama mesafe / el boyu
FINGERS_TOGETHER_MAX = 0.42  # bunun altı: parmaklar bitişik
FINGERS_SPREAD_MIN = 0.50  # bunun üstü: parmaklar ayrık (arada tekerlek açık kalır)

# Hareket durum makinesi
COOLDOWN_SECONDS = 1.2

# Kilit sistemi (Shaka hareketi veya L tuşu)
START_LOCKED = True
AUTO_LOCK_SECONDS = 10.0  # kilit açıkken bu süre el görülmezse kilitlenir
LOCK_COOLDOWN = 1.5  # iki Shaka geçişi arasındaki en kısa süre

# Dimmer: başparmak-işaret ucu oranı PINCH_MIN..PINCH_MAX -> DIMMER_MIN..1.0
PINCH_MIN = 0.25
PINCH_MAX = 1.40
DIMMER_MIN = 0.15

# İki açık el spotu: avuçlar arası mesafe / ortalama el boyu (bilek-orta parmak kökü)
TWO_HAND_DIST_MIN = 1.5
TWO_HAND_DIST_MAX = 7.0
TWO_HAND_SPOT_MIN_RADIUS = 110 * UI_SCALE  # Gaussian sigma, tam kare pikseli
TWO_HAND_SPOT_MAX_RADIUS = 420 * UI_SCALE

# Kadrajda 2 el varken tek el komutları susar; biri indikten sonra da bu süre kadar
TWO_HAND_RELEASE_COOLDOWN = 0.8

# Bölge seçimi (iki elle kıskaç)
PINCH_SELECT_THRESHOLD = 0.35  # başparmak-işaret ucu / el boyu bunun altındaysa kıskaç
PINCH_INDEX_REACH = 1.15  # işaret ucu bilekten en az bu kadar uzakta (yumrukla karışmasın)
ROI_HOLD_SECONDS = 0.8  # bölgeyi eklemek (veya hepsini silmek) için tutma süresi
ROI_STILL_TOLERANCE = 0.03  # "sabit" sayılan en büyük kayma (kare genişliğine oran)
ROI_MIN_SIZE_RATIO = 0.08  # eller bundan yakınsa bölgeler silinir, bundan dar seçim kaydedilmez
ROI_FEATHER_SIGMA = 6.0 * UI_SCALE  # kenar yumuşatma, 1/4 maske pikseli

# Bölge düzenleme hedefi
REGION_SELECT_HOLD_SECONDS = 0.6  # işaret parmağı bölgede (veya boşlukta) bu kadar sabit kalınca odak değişir
REGION_SELECT_MARGIN = 15 * UI_SCALE  # bölge sınırı toleransı, piksel
REGION_CLOSE_DWELL_SECONDS = 0.45  # odaktaki bölgenin X düğmesinde bu kadar durunca bölge silinir (tek seferlik)
REGION_TOGGLE_DWELL_SECONDS = 0.45  # güç, şekil, taşıma ve boyut düğmelerinde bekleme süresi (tek seferlik)
REGION_MOVE_STILL_SECONDS = 0.6  # elle taşımada/boyutlandırmada el bu kadar sabit kalınca onaylanır
REGION_MOVE_STILL_TOLERANCE = 0.012  # bu sırada sabit sayılan en büyük kayma (kare genişliğine oran)
REGION_MOVE_FAST_STEP = 0.05  # el bir adımda bu kadar (kare genişliğine oran) geride kalınca izleme en hızlıdır
REGION_MOVE_FAST_EMA = 0.9  # hızlı harekette izleme oranı; yavaşta EMA_POINTER
REGION_MOVE_FIST_SECONDS = 0.15  # yumruk bu kadar sürünce onaylanır (tek karelik hata sayılmaz)
REGION_MOVE_LOST_SECONDS = 3.0  # el bu kadar görünmezse bölge olduğu yerde bırakılır
REGION_MOVE_GAIN = 1.0  # iki elle boyutlandırma: eller 1 piksel açılınca genişlik/yükseklik kaç piksel artar
REGION_HANDLE_MARGIN = 18 * UI_SCALE  # fareyle köşe ve kenar tutamağı yakalama payı, piksel
REGION_WHEEL_STEP = 1.08  # fare tekerleğinin bir tıkında büyütme oranı
REGION_KEY_STEP = 2 * round(12 * UI_SCALE)  # ok tuşunun adımı, piksel; çift sayı: iki yana eşit bölünür
REGION_WIDGET_COOLDOWN = 0.8  # iki düğme tetiklemesi arası en az bekleme
REGION_WIDGET_GAP = 6 * UI_SCALE  # iki düğme arası
REGION_WIDGET_SIZE = 44 * UI_SCALE  # düğme kenarı, piksel
REGION_WIDGET_OFFSET = 22 * UI_SCALE  # düğmelerin kutudan dışarı payı; tutamakların payından (REGION_HANDLE_MARGIN) büyük
REGION_WIDGET_TOP = 82 * UI_SCALE  # düğmeler bunun üstüne çıkmaz: orada durum kapsülü var
REGION_WIDGET_HIT_MARGIN = 6 * UI_SCALE  # parmak titremesi için düğme çevresi payı
DIMMER_PICKUP = 0.15  # seçimden sonra parmak arası bu kadar değişmeden parlaklık oynamaz

# RGB renk tekeri (bir el parmaklar bitişik + diğer el işaret parmağı)
WHEEL_RADIUS = round(110 * UI_SCALE)
WHEEL_ALPHA = 0.75
WHEEL_MIN_SATURATION = 0.15
# "Custom RGB" modunun atmosferi
CUSTOM_DARKEN = 0.55
CUSTOM_VIGNETTE = 0.40
CUSTOM_TINT_STRENGTH = 0.60
CUSTOM_TINT_GAIN = 1.20
CUSTOM_RIM_HUE_SHIFT = 150 / 360  # karşı kenar tonu: seçilen renkten 150 derece ötesi


# Atmosfer modları.
# background_darken: oda arka planının orta gri parlaklığındaki düşüş (0..1).
# tint: (B, G, R) kanal çarpanları. vignette: arka planda köşe kararma oranı (0..1).
# rim: kişi kenar ışığının (B, G, R) rengi.
# rim_right: çift renkli kenar ışığında (G tuşu) sağ kenarın rengi; sol kenar rim'i kullanır.
# None: iki kenar da rim rengindedir.
@dataclass(frozen=True)
class LightMode:
    name: str  # HUD'da gösterilir, yalnızca ASCII
    background_darken: float
    tint: tuple
    vignette: float
    rim: tuple
    rim_right: tuple = None


MODES = (
    LightMode("Natural Daylight", 0.00, (1.00, 1.00, 1.00), 0.10, (90, 95, 100)),
    LightMode("Warm Tungsten", 0.35, (0.62, 0.88, 1.12), 0.35, (50, 140, 255),
              (150, 150, 255)),  # sıcak altın + yumuşak mercan
    LightMode("Cinema Night", 0.80, (1.18, 0.98, 0.62), 0.55, (255, 180, 50),
              (40, 150, 255)),  # soğuk mavi + sıcak kehribar
    LightMode("Neon Purple", 0.60, (1.22, 0.62, 1.10), 0.45, (255, 60, 220),
              (255, 210, 30)),  # neon magenta + elektrik camgöbeği
)
LIGHTS_OFF = LightMode("Lights Off", 0.80, (1.00, 0.68, 0.52), 0.65, (200, 130, 70))


@dataclass
class RegionState:
    """Kendi ışık ayarı olan bir bölge."""

    id: int  # ekranda #N; 1-9 tuşları bununla seçer
    bbox: tuple  # (x1, y1, x2, y2) piksel
    mode: LightMode
    custom_rgb: tuple = None  # (R, G, B); doluysa mode yerine bu renk kullanılır
    brightness: float = 1.0  # DIMMER_MIN..1.0
    enabled: bool = True  # False: bölgede arka plan ışığı görünür (ayarları korunur)
    shape: str = "rect"  # "rect" | "ellipse" (bbox içine oturan elips)

# Ön plan (kişi). Oda ne kadar kararırsa kararsın yüzün orta gri parlaklığı
# bu oranın altına inmez (1.0 = orijinal).
FOREGROUND_MIN_GAIN = 0.70
FOREGROUND_TINT_STRENGTH = 0.30  # mod renginin kişiye yansıma oranı
KEY_LIGHT_TINT = (0.95, 1.00, 1.06)  # karanlık modlarda hafif sıcak ön ışık

# Kenar ışığı
RIM_STRENGTH = 0.18
RIM_SIGMA = 1.0 * UI_SCALE  # 1/4 maske pikseli; büyüdükçe kenar ışığı kalınlaşır

# Arka plan bulanıklığı (F tuşu): Gauss sigması, tam kare pikseli. Sıra, tuşun geçiş sırasıdır.
BACKGROUND_BLUR = {"OFF": 0.0, "SOFT": 12.0 * UI_SCALE, "STRONG": 28.0 * UI_SCALE}

# Kişi segmentasyonu
SEGMENTATION_MODEL = 1  # manzara modeli
SEGMENTATION_INTERVAL = 2  # kaç karede bir çalışır; aradaki karelerde son maske kullanılır
MASK_LOW = 0.50  # bu olasılığın altı arka plan
MASK_HIGH = 0.85  # bu olasılığın üstü kişi
MASK_ERODE = 0  # hale kalırsa 1-2: maskeyi içeri çeker (1/4 maske pikseli)
MASK_BLUR = int(3 * UI_SCALE) | 1  # kenar yumuşatma çekirdeği (tek sayı)
MASK_EMA = 0.65  # yeni karenin ağırlığı; küçüldükçe titreme azalır, iz artar

GAMMA_MIN = 0.25
GAMMA_MAX = 1.90

# EMA katsayıları (kare başına; büyüdükçe geçiş hızlanır)
EMA_MODE = 0.12
EMA_DIMMER = 0.25
EMA_SPOT_POSITION = 0.35
EMA_SPOT_INTENSITY = 0.15
EMA_SPOT_RADIUS = 0.20
EMA_ROI = 0.20
EMA_BLUR = 0.15  # arka plan bulanıklığı

# Spot ışığı
SPOT_RADIUS = 200 * UI_SCALE  # Gaussian sigma, tam kare pikseli
SPOT_GAMMA = 1.60
SPOT_TINT = (0.92, 1.00, 1.06)
MASK_SCALE = 4  # maskeler 1/4 çözünürlükte hesaplanır

# Netleştirme (unsharp mask). 0.0: kapalı
SHARPEN_STRENGTH = 0.25
SHARPEN_SIGMA = 1.0  # piksel; büyüdükçe daha kalın kenarları belirginleştirir

# Otomatik düşük ışık: ortalama parlaklık (0-255) eşiğin altına inince devreye girer
AUTO_LOW_LIGHT = True
LOW_LIGHT_LUMA_THRESHOLD = 65  # bunun üstü: faktör 0 (aydınlık)
LOW_LIGHT_RANGE = 35  # eşiğin bu kadar altında faktör 1 (tam karanlık); arası yumuşak geçiş
LOW_LIGHT_GAMMA = 0.55  # algılama kopyasına tam karanlıkta uygulanan gamma (<1 aydınlatır)
LOW_LIGHT_CHECK_INTERVAL = 15  # parlaklık kaç karede bir ölçülür
EMA_LOW_LIGHT = 0.10  # faktörün kare başına hedefe yaklaşma hızı
LOW_LIGHT_ON = 0.5  # faktör bunu aşınca gevşek takip eşiği kullanılır
LOW_LIGHT_OFF = 0.2  # ve bunun altına inince normale döner (titremeyi önler)

# Yalnızca algılama kopyası: el takibi için kontrast artırma (ana çıktı değişmez)
LOW_LIGHT_CLAHE_CLIP = 2.5
LOW_LIGHT_CLAHE_GRID = (8, 8)
LOW_LIGHT_CLAHE_MIX = 0.5  # CLAHE sonucunun payı (1.0: tam CLAHE; gürültüyü de büyüttüğü için yarım)
LOW_LIGHT_DENOISE_KERNEL = 7  # gamma/CLAHE'den önce gürültüyü bastıran Gauss çekirdeği (tek sayı)
LOW_LIGHT_TRACKING_CONFIDENCE = 0.5  # düşük ışıkta MIN_TRACKING_CONFIDENCE yerine

# Çıktı: gürültü koruması
TEMPORAL_MAX_WEIGHT = 0.6  # tam karanlıkta önceki karenin en büyük payı
TEMPORAL_DIFF_LOW = 10  # bu piksel farkına kadar (gürültü) tam süzülür
TEMPORAL_DIFF_HIGH = 30  # bundan sonrası hareket sayılır, süzülmez (hayalet bırakmaz)
LOW_LIGHT_SCREEN_STRENGTH = 0.55  # aktif ışık bölgelerinde gölge kaldıran screen katkısı

# Hareket kombinasyonları
# Eşikler bilek-orta parmak kökü mesafesine oranlıdır. Parmak uçlarının kalınlığı yüzünden
# birbirine değen iki uç bile 0.15-0.30 görünür (PINCH_MIN gibi); bu yüzden 0.05 hiç tetiklenmez.
OK_SIGN_MAX_PINCH = 0.30  # OK: başparmak-işaret ucu bundan yakın, orta/yüzük/serçe açık
OK_SIGN_REACH = 1.55  # OK: orta/yüzük/serçe ucunun bileğe uzaklığı / kök uzaklığı bundan büyük (tam açık)
OK_SIGN_UPRIGHT_COS = 0.70  # OK: bu parmakların yönü avuç eksenine en az bu kadar paralel (dik)
OK_SIGN_PAIR_GUARD = 1.5  # iki el en son görüldükten sonra bu süre boyunca OK silmesi kapalı
OK_SIGN_HOLD_SECONDS = 0.7  # OK'i bu kadar tutmak seçili bölgeyi siler (Z tuşu gibi)
VICTORY_PAIR_HOLD_SECONDS = 0.6  # iki elle zafer: bölge atmosferini hepsine eşitler
# Kelebek pozu (yalnızca ORB_PASS)
BUTTERFLY_THUMB_MAX = 0.30  # iki başparmak ucu arası / ortalama el boyu
BUTTERFLY_PALM_MIN_CROSS = 0.20  # avuç içi kameraya dönük sayılması için en az |çarpım| (kenardan görünmesin)

# Parmak şıklatma (detector.HandTrackBook, ORB_PASS'te kelebekleri kristale ayırır); oranlar el boyuna göredir
SNAP_CONTACT_MAX = 0.38  # başparmak ucu 4 - orta parmak ucu 12 bundan yakınsa temas
SNAP_CONTACT_SECONDS = 0.03  # temas en az bu kadar (iki algılama) sürmeli: yumruğa kapanan elde parmaklar tek kare yan yana geçer
SNAP_RELEASE_DELTA = 0.30  # temastan sonra 4-12 mesafesindeki en az açılma
SNAP_MIDDLE_DROP = 0.22  # orta parmağın avuca doğru en az kıvrılması (uzanma oranındaki düşüş)
SNAP_MIDDLE_MOVED = 0.10  # orta parmak zaten kapalıysa bile en az bu kadar hareket etmeli (yalnız başparmak açılınca tetiklenmez)
SNAP_WINDOW_SECONDS = 0.32  # temastan şıklatma darbesine en uzun süre
SNAP_COOLDOWN_SECONDS = 0.65  # aynı elin iki şıklatması arasında en az süre

# Dimmer güvenliği: işaret parmağıyla bölgeye giderken parlaklık oynamasın
DIMMER_ENGAGE_DELTA = 0.30  # başparmak-işaret oranı bu pencerede bu kadar değişirse dimmer açılır
DIMMER_ENGAGE_WINDOW = 0.5  # saniye
DIMMER_IDLE_DELTA = 0.06  # oran bu kadardan az oynarsa ...
DIMMER_IDLE_SECONDS = 1.0  # ... bu süre boyunca dimmer yeniden kilitlenir

# Kristal kelebekler (effects/butterfly.py, ORB_PASS)
ORB_BUTTERFLY_HOLD_SECONDS = 0.20  # poz bu kadar sürünce kelebekler (ve parçacıklar) çıkmaya başlar
ORB_BUTTERFLY_MAX_COUNT = 16
ORB_BUTTERFLY_RATE = 7.0  # poz sürerken saniyede doğan kelebek
ORB_BUTTERFLY_SIZE = (24 * UI_SCALE, 38 * UI_SCALE)  # yarım kanat açıklığı, piksel
ORB_BUTTERFLY_FADE_IN = 0.25  # belirme süresi, sn; sonrasında kaybolmazlar
ORB_BUTTERFLY_CRUISE = (70 * UI_SCALE, 135 * UI_SCALE)  # süzülme hızı aralığı, piksel/sn
ORB_BUTTERFLY_MIN_SPEED = 45 * UI_SCALE
ORB_BUTTERFLY_MAX_SPEED = 240 * UI_SCALE  # doğuş hızı da budur
ORB_BUTTERFLY_MARGIN = 130 * UI_SCALE  # kenara bu kadar yaklaşınca içeri dönmeye başlar
ORB_BUTTERFLY_TURN = 3.5  # kenarda en hızlı dönüş, rad/sn
ORB_BUTTERFLY_SEPARATION = 110 * UI_SCALE  # bundan yakın kelebekler birbirini iter
ORB_BUTTERFLY_PUSH = 260 * UI_SCALE  # ayrışma ve kenar itkisi, piksel/sn^2
ORB_BUTTERFLY_FLAP_SPEED = (7.0, 11.0)  # kanat fazının hızı, rad/sn
ORB_BUTTERFLY_TILT = 0.50  # uçuş yönüne en çok yatma, rad
ORB_BUTTERFLY_FACET_GAIN = 0.62  # fasetlerin eklemeli parlaklığı
ORB_BUTTERFLY_LIGHT_THIN = 0.65  # sürü kadraja yayılınca çevre ışığının azalma oranı
ORB_BUTTERFLY_FIST_GRACE = 0.6  # şıklatan el yumruk gibi kapanır: bu süre FIST kristalleri toplamaz

# Diğer parçacık temaları (effects/particles.py): kelebek pozunda, P ile seçiliyken
PARTICLE_RATE = 11.0  # saniyede üretim
PARTICLE_MAX_COUNT = 45
PARTICLE_FADE_IN = 0.25
PARTICLE_FADE_OUT = 0.7


@dataclass(frozen=True)
class ParticleStyle:
    """Parçacık temalarının ayarları; ikililer (en az, en çok) aralığıdır."""

    rate: float  # PARTICLE_RATE'in katı
    life: tuple  # saniye
    size: tuple  # sprite yarıçapı, piksel
    rise: tuple  # yukarı hız, piksel/sn; negatif: aşağı
    sway: tuple  # sağa-sola salınım genliği, piksel
    sway_hz: tuple
    wobble: tuple  # ikinci, dikey ağırlıklı salınımın genliği, piksel
    flap_hz: tuple  # nabız, titreme veya dönüş hızı
    palette: tuple  # (B, G, R) renkler


PARTICLE_THEMES = ("BUTTERFLY", "FIREFLY", "EMBERS", "SNOW")  # P tuşunun sırası; HUD için ASCII. BUTTERFLY: kristal kelebekler
PARTICLE_STYLES = {
    "FIREFLY": ParticleStyle(
        1.0, (3.0, 4.5), (13 * UI_SCALE, 22 * UI_SCALE), (8 * UI_SCALE, 34 * UI_SCALE),
        (26 * UI_SCALE, 60 * UI_SCALE), (0.18, 0.40), (12 * UI_SCALE, 30 * UI_SCALE), (0.5, 1.0),
        ((70, 245, 215), (60, 225, 255), (110, 255, 170))),
    "EMBERS": ParticleStyle(
        2.0, (1.1, 1.9), (11 * UI_SCALE, 20 * UI_SCALE), (150 * UI_SCALE, 280 * UI_SCALE),
        (6 * UI_SCALE, 20 * UI_SCALE), (0.8, 1.6), (0.0, 5 * UI_SCALE), (4.0, 8.0),
        ((25, 95, 255), (35, 150, 255), (60, 200, 255))),
    "SNOW": ParticleStyle(
        1.0, (3.5, 5.0), (9 * UI_SCALE, 16 * UI_SCALE), (-95 * UI_SCALE, -50 * UI_SCALE),
        (10 * UI_SCALE, 28 * UI_SCALE), (0.25, 0.55), (0.0, 4 * UI_SCALE), (0.3, 0.9),
        ((255, 250, 245), (255, 238, 215), (255, 225, 190))),
}

# Işık Paslaşma (Light Orb Pass): effects.LightOrbSystem, detector.HandTrackBook
ORB_MAX_HANDS = 4  # mod açıkken algılanan en çok el (iki kişi); kapalıyken MAX_NUM_HANDS
ORB_THROW_SPEED_THRESHOLD = 420 * UI_SCALE  # fırlatma için el hızı, piksel/sn (kısa bilek savurması yeter)
ORB_MAX_SPEED = 2200 * UI_SCALE  # topun en yüksek hızı, piksel/sn
ORB_CATCH_RADIUS = 95 * UI_SCALE  # avuç merkezi - top mesafesi, piksel
ORB_THROW_COOLDOWN_SEC = 0.22  # fırlatan elin geri yakalama engeli
ORB_DAMPING = 0.985  # 30 FPS'lik kare başına hız çarpanı (süreye göre ölçeklenir)
ORB_SPAWN_HOLD = 0.3  # modu açtıktan sonra açık elin topu doğurması için bekleme, sn
ORB_FOLLOW_HZ = 18.0  # tutulan topun avuç merkezini izleme hızı
ORB_RADIUS = 18 * UI_SCALE  # beyaz-sıcak çekirdek yarıçapı (16-20), piksel; sekme payı da bu
ORB_GLOW_RADIUS = 54 * UI_SCALE  # renkli dış parlama yarıçapı (48-60), piksel
ORB_CATCH_GRACE = 0.25  # yakalama/doğma sonrası fırlatma yok (hızlı yakalayan el topu hemen geri atmasın)
ORB_GRIP_FIST_SECONDS = 0.15  # tutan el bu süre yumruksa top avuca kilitlenir (GRIPPED); kısa bulanıklık sayılmaz
ORB_GRIP_RELEASE_SECONDS = 0.08  # yumruk bu süre açık kalırsa kilit çözülür, savurma fırlatır
ORB_COLORS = (  # C tuşu paleti (B, G, R): altın, camgöbeği, magenta, ateş turuncusu, zümrüt, buz mavisi
    (60, 200, 255), (255, 230, 40), (230, 50, 255), (30, 110, 255), (120, 220, 60), (255, 200, 150),
)
MODE_SWITCH_THREE_HOLD_SECONDS = 0.75  # THREE pozu bu kadar sabit tutulursa LIGHTING <-> ORB_PASS
MODE_SWITCH_MAX_SPEED = 200 * UI_SCALE  # THREE için en çok el hızı, piksel/sn (savurma sayılmaz)
MODE_SWITCH_COOLDOWN = 1.0  # geçişten sonra yeni geçiş için bekleme, sn
MODE_SWITCH_GRACE = 0.15  # THREE kısa süre (algılama titremesi) kaybolursa dolum sıfırlanmaz
LANTERN_FIST_HOLD_SECONDS = 2.0  # LIGHTING'de kararlı FIST bu kadar sürerse El Feneri
LANTERN_RING_START = 0.3  # dolum halkası yumruğun bu saniyesinde görünür olur
LANTERN_OPEN_HOLD = 0.15  # fener açıkken OPEN/TOGETHER bu kadar kararlıysa ışık odaya dağılır
LANTERN_DISPERSE_SECONDS = 0.40  # avuç açılınca ışığın elden odaya genişleme süresi
LANTERN_LOST_SECONDS = 1.5  # fenerde el bu kadar görünmezse ışık sessizce normale döner
LANTERN_TRACK_GATE = 350 * UI_SCALE  # fener elinin kareler arası eşleşme mesafesi, piksel
LANTERN_FLOOR = 0.12  # fenerdeyken oda ışığının taban seviyesi (0.10-0.15)
LANTERN_RADIUS = 230 * UI_SCALE  # ışık demetinin yarıçapı, piksel
LANTERN_GLOW = 0.65  # demet merkezindeki renkli ışık katkısı
LANTERN_EMA_LEVEL = 0.12  # kısılma/açılma hızı (kare başına)
LANTERN_EMA_POSITION = 0.35  # feneri eli izleme yumuşatması
ORB_LOSS_THROW_SPEED = 250 * UI_SCALE  # tutan el bundan hızlıyken kaybolursa top son hızla fırlar
ORB_TRAIL_POINTS = 12  # kuyruk noktası sayısı (10-14)
ORB_RING_SECONDS = 0.30  # yakalama halkası süresi
ORB_HAND_LOST_SECONDS = 0.5  # tutan el bu kadar görünmezse top bırakılır
ORB_FADE_HZ = 6.0  # top açılıp sönerken ışık yoğunluğunun EMA hızı
ORB_DEFAULT_COLOR = (90, 205, 255)  # (B, G, R) sıcak altın; seçili renk yoksa
# El takibi (detector.HandTrackBook)
ORB_TRACK_GATE = 240 * UI_SCALE  # aynı elin kareler arası en büyük yer değiştirmesi
ORB_TRACK_TTL = 0.4  # görünmeyen kimliğin saklanma süresi, sn
ORB_VELOCITY_FRAMES = 2  # hız için son kare sayısı: kısa savurmalar ezilmesin
# Topun çevre ışığı (lighting.py)
ORB_LIGHT_RADIUS = 145 * UI_SCALE  # yalnızca topun yakınındaki el ve yüz (130-160)
ORB_LIGHT_GAIN = 0.9  # ışık alan pikselin çarpma payı
ORB_LIGHT_SCREEN = 0.65  # gölgeleri kaldıran screen payı

# Enerji portalı (ORB_PASS): top eldeyken 5 parmak tam açık (başparmak dışarıda) sabit tutulunca
FIVE_THUMB_SPLAY_MIN = 0.90  # gerçek kayıtta (20261215_205513) rahat açık el 0.80-0.84, bilerek açılmış el 0.90-1.02; eski 0.80 değeri rahat açık eli sınırda tutuyordu. başparmak ucu 4 - işaret kökü 5 uzaklığı / el boyu bunun üstünde: tam açık
ORB_PORTAL_HOLD_SECONDS = 0.80  # FIVE_SPLAYED bu kadar sabit tutulunca top PORTAL olur
ORB_PORTAL_RING_START = 0.25  # şarj halkası bu andan itibaren görünür
ORB_PORTAL_MAX_SPEED = 180 * UI_SCALE  # bunun altında "sabit"; hızlanırsa şarj sıfırlanır
ORB_PORTAL_RADIUS = 85 * UI_SCALE  # portal yarıçapı, piksel
ORB_PORTAL_OPEN_SECONDS = 0.25  # küçük toptan portala genişleme
ORB_PORTAL_CLOSE_SECONDS = 0.20  # FIST sonrası portaldan küçük topa dönüş
ORB_PORTAL_FIST_SECONDS = 0.25  # portal formunda bu kadar yumruk portalı kapatır
ORB_PORTAL_SPARKS = 22  # eşzamanlı kıvılcım sayısı (18-24)
ORB_PORTAL_SPARK_LIFE = 0.55  # kıvılcım ömrü, sn
ORB_PORTAL_LIGHT_RADIUS = 210 * UI_SCALE  # portalın çevre aydınlatma yarıçapı
ORB_PORTAL_PULSE_HZ = 2.2
ORB_PORTAL_PULSE_DEPTH = 0.15

# Veri kaybı güvenliği
CLEAR_ALL_HOLD_SECONDS = 2.0  # birleşik kıskaç bu kadar tutulursa TÜM bölgeler silinir
CLEAR_ALL_GRACE_SECONDS = 0.5  # kıskaç birleştikten sonra bu süre hiçbir şey başlamaz (kırmızı halka da yok)
VICTORY_HOLD_SECONDS = 0.35  # tek el ZAFER mod değiştirmeden önce bu kadar sabit durmalı
OK_SIGN_ENTRY_SECONDS = 0.35  # OK silme sayacı (ve halkası) bu giriş beklemesinden sonra başlar
SHAKA_TWO_HAND_HOLD_SECONDS = 0.8  # iki el kadrajdayken Shaka kilidi için kararlı tutma süresi
WHEEL_STICKY_FINGERS = 3  # tekerlek açıkken avuç elinde en az bu kadar parmak yeter (histerezis)
UNDO_LIMIT = 5  # geri alma yığını derinliği
UNDO_COALESCE_SECONDS = 0.8  # sürekli ayarlar (dimmer, tekerlek) bu aralıktan sık ise tek adım sayılır
PRESET_DIR = "presets"  # sahne presetleri (F1-F5), uygulama klasörünün altında
PRESET_SLOTS = 5
NOTICE_SECONDS = 1.2  # HUD bildirimi (UNDO) ekranda kalma süresi

# El takibi kararlılığı
ONE_EURO_MIN_CUTOFF = 1.2  # landmark filtresi: durağanken kesim frekansı (Hz)
ONE_EURO_BETA = 0.015  # hız arttıkça kesimi yükseltir (gecikme azalır)
ONE_EURO_D_CUTOFF = 1.0  # türev (hız) yumuşatma kesimi
ONE_EURO_RESET_SECONDS = 1.0  # bu kadar görünmeyen elin filtre durumu silinir
ONE_EURO_MAX_GAP = 0.25  # kareler arası bu aralıktan uzunsa filtre o noktadan yeniden başlar
FINGER_OPEN_MARGIN = 0.18  # kapalı parmak yalnızca bunun üstünde açılır (histerezis)
FINGER_CLOSE_MARGIN = 0.10  # açık parmak yalnızca bunun altında kapanır
DEBOUNCE_WINDOW_SECONDS = 0.28  # zaman bazlı kayan pencere
DEBOUNCE_MIN_SHARE = 0.70  # pencere örneklerinin en az bu oranı aynı hareket olmalı
DEBOUNCE_MIN_SAMPLES = 3  # ve en az bu kadar örnek
GLITCH_SECONDS = 0.10  # farklı hareket bu kadar sürerse tutma/dolum sayaçları sıfırlanır
HANDEDNESS_VOTE = 7  # sağ/sol etiketi için son bu kadar etiketin çoğunluğu

# --- Arka plan segmentasyonu, yardim ekrani, kayit ---
SEGMENTATION_ASYNC = True  # kisi segmentasyonu ayri is parcaciginda; ana dongu beklemez
SEGMENTATION_ASYNC_INTERVAL = 1  # is parciginda her hazir karede calisir (dongu zaten beklemez)
RECORD_SECONDS = 10.0  # B tusu: bu kadar saniyelik landmark akisi kaydedilir (otomatik durur)
RECORD_DIR = "recordings"
HELP_ALPHA = 0.72  # yardim panelinin arka plan opakligi
HELP_MAX_WIDTH = 0.42  # yardim paneli sag kenarda karenin en cok bu oranini kaplar
POSE_LABEL_SCALE = 0.9  # el yanindaki poz etiketi boyutu

# --- Ses tepkili isik (audio.py, effects.AudioLightMapper) ---
AUDIO_BLOCKSIZE = 1024  # sounddevice callback blok boyu (ornek)
AUDIO_NOISE_FLOOR = 0.008  # bu RMS altindaki ses sessizlik sayilir (-1..1 olcegi)
AUDIO_AGC_SECONDS = 4.0  # otomatik kazanc: son bu kadar saniyenin tepe degerine gore normalize
AUDIO_AGC_MIN_RANGE = 0.02  # tepe bundan kucukse bolen bu olur (sessizlik buyutulmez)
AUDIO_BANDS = ((20, 200), (200, 2000), (2000, 8000))  # Bas, Mid, Tiz (Hz)
AUDIO_SPECTRUM_BANDS = 16  # AudioState.spectrum: logaritmik bant sayisi
AUDIO_SPECTRUM_RANGE = (20, 8000)  # Hz
AUDIO_SPECTRUM_SHARE = 0.35  # bir bandin AGC boleni en az, en guclu bandin tepesinin bu kadari (sekil korunur)
AUDIO_ATTACK = 0.65  # yumusatma: yukselirken hizli (blok basina, 1024 ornek @44.1 kHz)
AUDIO_RELEASE = 0.15  # yumusatma: dusurken yavas
AUDIO_BEAT_RATIO = 1.45  # bas, son AUDIO_BEAT_HISTORY ortalamasinin bu kati asarsa vurus
AUDIO_BEAT_COOLDOWN = 0.25  # iki vurus arasi en az sure (sn)
AUDIO_BEAT_MIN = 0.25  # normalize bas bunun altindaysa vurus sayilmaz
AUDIO_BEAT_HISTORY = 1.0  # vurus ortalamasi penceresi (sn)
AUDIO_MULT_MIN = 0.65  # PULSE: parlaklik carpani alt siniri
AUDIO_MULT_MAX = 1.35  # PULSE: parlaklik carpani ust siniri
AUDIO_PRESENCE_GAIN = 3.0  # seviye*bu kadar 1'e ulasinca isik tam modulasyona girer (sessizlik = nötr)
AUDIO_BEAT_FLASH = 0.25  # BEAT: vurusta suruse eklenen kisa parlama
AUDIO_FLASH_DECAY = 6.0  # parlama sonumu (1/sn)
AUDIO_LIGHT_EMA = 0.35  # modulasyon sirasinda isik parlakligi icin en az EMA (kare basina)
AUDIO_COLOR_EMA = 0.10  # BEAT renk gecisi (kare basina)
AUDIO_PULSE_MIN = 0.85  # ORB_PASS topu/portali ve LANTERN: bas ile nabiz carpani alt siniri (sessizlik = 1.0)
AUDIO_PULSE_MAX = 1.25  # ust sinir
# "SYS": Windows sistem sesi (WASAPI loopback), "MIC": mikrofon
AUDIO_SOURCE = os.environ.get("KAMERA_AUDIO_SOURCE", "").upper()
if AUDIO_SOURCE not in ("SYS", "MIC"):
    AUDIO_SOURCE = "SYS"
AUDIO_STYLES = ("PULSE", "BEAT", "BANDS")
AUDIO_PALETTE = (  # BEAT: uyumlu palet, (R, G, B)
    (255, 70, 120), (255, 150, 50), (255, 220, 80), (80, 220, 160), (70, 140, 255), (170, 90, 255),
)

# Kristal Sürüsü (ORB_PASS): top eldeyken VICTORY 0.35 sn -> kristallere ayrılır; FIST 0.35 sn -> toplanır
ORB_CRYSTAL_HOLD_SECONDS = 0.35  # elde VICTORY bu kadar sabit tutulunca top kristallere ayrılır
ORB_CRYSTAL_COUNT = 46  # kristal sayısı
ORB_CRYSTAL_GATHER_FIST_SECONDS = 0.35  # sürüde FIST bu kadar tutulunca kristaller toplanır
ORB_CRYSTAL_GATHER_SECONDS = 0.30  # manyetik toplanma süresi
ORB_CRYSTAL_SIZE = (4, 10)  # kristal boyu aralığı, piksel (UI_SCALE ile çarpılır)
ORB_CRYSTAL_BURST_SPEED = (450, 900)  # patlama hızı aralığı, piksel/sn
ORB_CRYSTAL_SWIPE_SPEED = 380 * UI_SCALE  # bu el hızında sürü o yöne fırlar, kenardan seker
ORB_CRYSTAL_FOLLOW = 55.0  # elin hedef noktasına yay katsayısı
ORB_CRYSTAL_PUSH = 2.6  # el hız vektörünün yönlendirme itkisi
ORB_CRYSTAL_SEPARATION = 54 * UI_SCALE  # birbirinden ayrışma mesafesi, piksel
ORB_CRYSTAL_MAX_SPEED = 1900 * UI_SCALE
ORB_CRYSTAL_GLOW = 2.4  # parlama yarıçapı = boy * bu
ORB_CRYSTAL_LIGHT = 0.85  # sürünün çevre aydınlatma yoğunluğu çarpanı
ORB_CRYSTAL_SPREAD_FULL = 260 * UI_SCALE  # bu yayılımda çevre ışığı geniş çekirdeğe geçer

# Kristal Sürüsü görünümü: holografik/prizmatik cam. Her tema BGR renk dörtlüsü (primary, secondary, accent, specular).
CRYSTAL_THEMES = (
    ("HOLOGRAPHIC_PRISM", (255, 215, 90), (225, 70, 255), (110, 195, 255), (255, 252, 246)),  # buz mavisi / fuşya / altın-şeftali
    ("AURORA_ICE", (205, 255, 80), (255, 130, 110), (130, 255, 190), (255, 255, 246)),  # turkuaz-yeşil / mavi-mor / nane
    ("SUNSET_OPAL", (95, 145, 255), (175, 80, 255), (235, 232, 130), (228, 246, 255)),  # mercan / pembe / opal akuamarin
    ("AMETHYST_GOLD", (255, 105, 175), (240, 75, 120), (75, 205, 255), (236, 250, 255)),  # ametist / indigo / altın
    ("NEON_LAGOON", (235, 255, 20), (150, 30, 255), (60, 235, 255), (255, 255, 240)),  # neon camgöbeği / magenta / sarı
    ("LASER_LIME", (90, 255, 140), (255, 90, 190), (255, 230, 90), (245, 255, 250)),  # lazer yeşil / mor / buz mavisi
)
CRYSTAL_THEME_DEFAULT = 0
CRYSTAL_THEME_EMA = 8.0  # tema geçişi renk yumuşatma hızı (1/sn)
CRYSTAL_FACET_GAIN = 0.6  # faset katmanının eklemeli parlaklığı
CRYSTAL_CHROMA_PX = 1.5  # kromatik kenar kayması, piksel (UI_SCALE ile çarpılır)
CRYSTAL_DUST_COUNT = 42  # arka plan bokeh/prizma tozu
CRYSTAL_DUST_SIZE = (1.5, 4)  # toz noktası boyu, piksel
CRYSTAL_FG_COUNT = 5  # ön plan bulanık kristal
CRYSTAL_FG_SIZE = (14, 24)  # ön plan kristal boyu, piksel
CRYSTAL_FG_TETHER = 240  # ön plan parçalarının serbest sürüde sürü merkezine en çok uzaklığı (paralaks zarfı), piksel
CRYSTAL_SHATTER_CARRY = 0.6  # kelebekten kopan parçaların taşıdığı uçuş hızı oranı
CRYSTAL_DUST_DIVISOR = 1.8  # toz boyu -> 1/4 katman yarıçapı bölücüsü (küçük: daha iri, seçilir bokeh)
CRYSTAL_DUST_BOOST = 2.2  # 1/4 katmanda küçük toz noktalarının parlaklık telafisi (üst sınır)
CRYSTAL_DUST_CORES = 6  # net katmanda parlak çekirdek alan en yakın toz sayısı
CRYSTAL_DUST_CORE_GAIN = 0.55  # toz çekirdeği parlaklığı (toz renginin oranı)

# Ses tepkili renk (M açıkken): bas vuruşunda top/portal rengi ve kristal teması bir sonrakine geçer
AUDIO_ORB_COLOR_COOLDOWN = 0.35  # iki renk değişimi arası en az süre, sn
AUDIO_ORB_COLOR_SECONDS = 0.22  # renk geçişinin süresi (lerp), sn
AUDIO_CRYSTAL_SHIFT = 2.4  # mid enerjisinin faset renk kaymasına katkısı (radyan)
AUDIO_CRYSTAL_GLINT = 0.6  # treble enerjisinin parıltıya katkısı

# Kristal Hortumu (CRYSTAL_TORNADO): sürüde FIVE_SPLAYED 0.35 sn -> elin üzerinde dönen konik sarmal
ORB_VORTEX_HOLD_SECONDS = 0.35  # sürüde FIVE_SPLAYED (hortuma giriş) ve hortumda VICTORY (fırlatma) tutma süresi
ORB_VORTEX_PULL_SECONDS = 0.35  # kristallerin huni yörüngelerine yumuşak çekilme süresi
ORB_VORTEX_R_BOT = 18 * UI_SCALE  # huni alt yarıçapı, piksel
ORB_VORTEX_R_TOP = 115 * UI_SCALE  # huni üst yarıçapı
ORB_VORTEX_HEIGHT = 250 * UI_SCALE  # tek elde varsayılan huni boyu (avuçtan yukarı)
ORB_VORTEX_EXPONENT = 1.35  # r(h) = r_bot + (r_top - r_bot) * h ** exponent
ORB_VORTEX_TILT_Y = 0.24  # elips eğimi (sahte 3B)
ORB_VORTEX_SPIN = 7.5  # alt katman açısal hızı, rad/sn
ORB_VORTEX_SPIN_DECAY = 0.62  # üst katman bu oranda daha yavaş (açısal momentum hissi)
ORB_VORTEX_RISE = 0.20  # normalize yükselme hızı, 1/sn
ORB_VORTEX_FRONT = (1.15, 1.0)  # z > 0 (ön yüz): (boyut çarpanı, parlaklık)
ORB_VORTEX_BACK = (0.72, 0.55)  # z < 0 (arka yüz): (boyut çarpanı, parlaklık)
ORB_VORTEX_ANCHOR_TAU = 0.05  # huni eksenini elin noktasına bağlayan gecikme, sn
ORB_VORTEX_FLING_RADIAL = 220 * UI_SCALE  # fırlatmada teğetsel hıza eklenen dışa itki, px/sn
ORB_VORTEX_BASS_RADIUS = 0.18  # bas enerjisiyle huni yarıçapı nabzı
ORB_VORTEX_BEAT_KICK = 0.25  # bas vuruşunda anlık genişleme

# Hortum: sarmal şeritler, tek/iki el fiziği, müzik dalgası
ORB_VORTEX_RIBBONS = 4  # aşağıdan yukarı dönen ince enerji şeridi sayısı (3-4)
ORB_VORTEX_RIBBON_TWIST = 5.5  # şeridin tepeye kadar sarım açısı, rad
ORB_VORTEX_RING_RADIUS = 2.4  # taban halkası yarıçapı = R_BOT * bu
ORB_VORTEX_LAG_TAU = 0.22  # üst katmanların tabana yay gecikmesi, sn (S-eğrisi)
ORB_VORTEX_BEND = 1.0  # gecikme farkının eğrilmeye katkısı
ORB_VORTEX_FAST_SPEED = 380 * UI_SCALE  # bu el hızında dönüş kısa süre ivmelenir
ORB_VORTEX_SPIN_BOOST = 1.2  # hızlı el / vuruşta açısal hız artışı (oran)
ORB_VORTEX_BOOST_TAU = 0.4  # ivmelenmenin sönme süresi, sn
ORB_VORTEX_LEN_MIN = 160 * UI_SCALE  # iki elle hortum boyu alt sınırı
ORB_VORTEX_LEN_MAX = 960 * UI_SCALE  # üst sınırı (eller geniş açılınca uç gerçekten diğer ele ulaşsın)
ORB_VORTEX_BRIDGE_START = 280 * UI_SCALE  # iki el arası bunun altında saf genişleyen huni
ORB_VORTEX_BRIDGE_FULL = 440 * UI_SCALE  # bunun üstünde tam genişleyip daralan köprü / iğ
ORB_VORTEX_BRIDGE_R_MID = 110 * UI_SCALE  # köprü ortasındaki en geniş yarıçap
ORB_VORTEX_BRIDGE_TAU = 0.12  # köprü katsayısı EMA süresi (sn)
ORB_VORTEX_WAVE_SECONDS = 0.35  # bas vuruşu parlama dalgasının tabandan tepeye yükselme süresi
ORB_VORTEX_WAVE_GAIN = 1.2  # dalga tepe parlaklık artışı

# Kişi arkası ses katmanı (effects/back_aura.py, E tuşu). Boylar tam kare pikselidir.
BACK_AURA_MODES = ("OFF", "AURA", "SPECTRUM", "WAVE")  # sıra, tuşun geçiş sırasıdır
BACK_AURA_DEFAULT_COLOR = (255, 190, 110)  # (B, G, R) yumuşak buz mavisi; tema rengi yoksa
BACK_AURA_FADE_TAU = 0.25  # açılma/sönme ve renk geçişi süresi, sn
BACK_AURA_FOLLOW_TAU = 0.20  # kişinin kütle merkezini izleme süresi, sn
BACK_AURA_AUDIO_TAU = 0.05  # bant değerlerinin ek yumuşatması, sn
BACK_AURA_MIN_AREA = 0.01  # maskenin en az bu oranı doluysa kişi var sayılır
BACK_AURA_IDLE = 0.40  # sessizlikte halenin gücü (0..1)
BACK_AURA_BREATH_SECONDS = 4.5  # nefes döngüsü
BACK_AURA_INNER_SIGMA = 10 * UI_SCALE  # iç katman (tiz)
BACK_AURA_MID_SIGMA = 32 * UI_SCALE  # orta katman (mid)
BACK_AURA_OUTER_SIGMA = 70 * UI_SCALE  # dış katman (bas)
BACK_AURA_BASS_SPREAD = 0.6  # bas 1.0 iken dış katmanın genişleme oranı
BACK_AURA_MID_HUE = 0.12  # mid 1.0 iken orta katmanın ton kayması (tam tur = 1)
BACK_AURA_RING_SECONDS = 0.8  # bas halkasının ömrü
BACK_AURA_RING_SPEED = 620 * UI_SCALE  # halkanın yayılma hızı, piksel/sn
BACK_AURA_BAR_LENGTH = 150 * UI_SCALE  # en uzun spektrum çubuğu
BACK_AURA_ARC_DEGREES = 125  # yayın tepeden her iki yana açısı
BACK_AURA_BAR_HUE = 0.14  # bastan tize çubuk ton kayması
BACK_AURA_WAVE_HEIGHT = 540 * UI_SCALE  # WAVE dalgasının aktığı şeridin yüksekliği
BACK_AURA_WAVE_IDLE = 0.34  # sessizlikte dalganın seviyesi (0..1)
BACK_AURA_WAVE_GLOW_SIGMA = 14 * UI_SCALE  # neon halenin yumuşaklığı

# Neon ses dalgası (effects/audio_wave.py): önizlemenin sol altında, M ile ses açıkken.
AUDIO_WAVE_SIZE = (260 * UI_SCALE, 88 * UI_SCALE)  # kutu genişliği ve yüksekliği, piksel
AUDIO_WAVE_MARGIN = 12 * UI_SCALE  # karenin sol ve alt kenarına uzaklık
AUDIO_WAVE_SHADE = 0.80  # arkadaki koyu gölgenin ortadaki gücü (0..1)
AUDIO_WAVE_GLOW_SIGMA = 3.5 * UI_SCALE  # neon halenin yumuşaklığı
AUDIO_WAVE_RISE_TAU = 0.04  # dalganın yükselme süresi, sn
AUDIO_WAVE_FALL_TAU = 0.18  # alçalma süresi
AUDIO_WAVE_FLASH_TAU = 0.16  # vuruş parlamasının sönme süresi
AUDIO_WAVE_BREATH_SECONDS = 4.0  # sessizlikteki çizginin nefes döngüsü

# İki el arası plazma arkı (effects/plasma_arc.py, Q tuşu). Boylar 720p pikselidir.
PLASMA_HOLD_SECONDS = 0.35  # ORB PASS: iki kıskaç bu kadar tutulunca açılır, yumruk bu kadar tutulunca kapanır
PLASMA_COLORS = ((255, 225, 60), (255, 70, 170))  # (B, G, R) camgöbeği ana, mor ikincil; tema rengi yoksa
PLASMA_SIDE_HUE = 0.14  # tema renginde ikincil hatların ton kayması (tam tur = 1)
PLASMA_MAX_DIST = 620 * UI_SCALE  # iki el arası bunu aşınca ark incelip zayıflar
PLASMA_BREAK_DIST = 960 * UI_SCALE  # bu mesafede kıvılcım saçarak kopar
PLASMA_MAX_SWING = 190 * UI_SCALE  # hattın eksenden en çok sapması
PLASMA_REFRESH_HZ = 13.0  # fraktal biçimin yenilenme hızı; eller bitişikken iki katı
PLASMA_RISE_TAU = 0.06  # arkın belirme süresi, sn
PLASMA_FALL_TAU = 0.10  # sönme süresi
PLASMA_GRIP_TAU = 0.08  # uçların avuç merkezi ile kıskaç ucu arasındaki geçişi
PLASMA_BASS_TAU = 0.05  # basın ek yumuşatması
PLASMA_FLASH_TAU = 0.13  # vuruş parlamasının sönme süresi
PLASMA_BRANCH_LENGTH = 130 * UI_SCALE  # vuruşta fırlayan en uzun çatal
PLASMA_BRANCH_LIFE = 0.24  # çatalın ömrü, sn
PLASMA_CONTACT_RADIUS = 22 * UI_SCALE  # avuçtaki plazma çekirdeğinin yarıçapı
PLASMA_GLOW_SIGMA = 10 * UI_SCALE  # neon halenin yumuşaklığı
PLASMA_SHADE = 0.55  # arkın altındaki zeminin en çok kısılma oranı (0..1)
PLASMA_BREAK_SPARKS = 22  # kopma anındaki kıvılcım
PLASMA_STRETCH_SPARKS = 30  # gerilen arkın saniyedeki en çok kıvılcımı
PLASMA_MAX_SPARKS = 48
PLASMA_SPARK_LIFE = 0.35  # sn
PLASMA_SPARK_SPEED = 380 * UI_SCALE  # piksel/sn
PLASMA_SPARK_GRAVITY = 700 * UI_SCALE  # piksel/sn^2

# Işıkla çizim (effects/light_paint.py, W tuşu)
PAINT_MODES = ("OFF", "FADE", "HOLD")  # sıra, tuşun geçiş sırasıdır
PAINT_COLORS = ((255, 225, 60), (190, 60, 255), (90, 255, 150), (50, 160, 255), (255, 90, 160))  # (B, G, R); ışık modunun rengi yoksa her çizgide sıradaki
PAINT_FADE_SECONDS = 3.5  # FADE: bir noktanın ömrü
PAINT_FADE_START = 0.30  # ömrün bu oranına kadar tam parlak
PAINT_MAX_POINTS = 1500  # bütün çizgilerdeki toplam nokta; aşılınca en eski çizgi silinir
PAINT_MAX_STROKES = 80
PAINT_SMOOTH_TAU = 0.045  # kalem ucunun EMA süresi, sn
PAINT_MIN_STEP = 3 * UI_SCALE  # iki nokta arası en az uzaklık, piksel
PAINT_MIN_LENGTH = 14 * UI_SCALE  # daha kısa parça çizgi sayılmaz (poz geçişi titremesi)
PAINT_MAX_JUMP = 260 * UI_SCALE  # parmak ucu bir karede bundan çok sıçrarsa çizgi kesilir
PAINT_WIDTH_SLOW = 9 * UI_SCALE  # yavaş çizerken kalınlık, piksel
PAINT_WIDTH_FAST = 3 * UI_SCALE  # hızlı savururken
PAINT_FAST_SPEED = 1500 * UI_SCALE  # en ince çizgiye ulaşılan hız, piksel/sn
PAINT_TAPER = 26 * UI_SCALE  # çizgi uçlarının incelme boyu
PAINT_TIP_RADIUS = 16 * UI_SCALE  # kalem ucundaki kıvılcım
PAINT_GLOW_SIGMA = 8 * UI_SCALE  # neon halenin yumuşaklığı
PAINT_SHADE = 0.55  # izlerin altındaki zeminin en çok kısılma oranı (0..1)
PAINT_BEAT_GAIN = 0.35  # vuruşta en çok parlama artışı
PAINT_FLASH_TAU = 0.15  # vuruş parlamasının sönme süresi, sn
