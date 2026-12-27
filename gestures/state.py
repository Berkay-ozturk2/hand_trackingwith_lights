"""Durum makinesinin ışık motoruna ve HUD'a verdiği merkezi kontrol durumu."""

from dataclasses import dataclass, field

import config
from gestures.classify import Gesture


@dataclass
class ControlState:
    """Durum makinesinin ışık motoruna verdiği hedef değerler.

    Alanlar mantıksal olarak 4 gruba ayrılır: aydınlatma, bölgeler/dönüşüm, geçici
    etkileşim geri bildirimi ve çalışma modu. Düz öznitelik arayüzü ışık motoru,
    HUD ve preset katmanlarıyla uyumluluk için korunur.
    """

    # ---- Aydınlatma & efekt tercihleri ----
    mode_index: int = 0
    lights_off: bool = False
    split_rim: bool = True  # G tuşu: kişinin sol ve sağ kenarı ayrı renkte
    bokeh: str = "OFF"  # F tuşu: config.BACKGROUND_BLUR kademesi
    back_aura: str = "OFF"  # E tuşu: config.BACK_AURA_MODES
    paint_mode: str = "OFF"  # W tuşu: config.PAINT_MODES (ışıkla çizim)
    dimmer: float = 1.0
    custom_rgb: tuple = None  # (R, G, B); None: hazır modlar
    spot_active: bool = False
    spot_center: tuple = None  # el görünmüyorsa None
    spot_radius: float = None  # None: config.SPOT_RADIUS

    # ---- Bölgeler & düzenleme ----
    regions: list = field(default_factory=list)  # [RegionState]; boş: tüm kare
    selected_region_idx: int = None  # düzenlenen bölgenin listedeki sırası; None: hedef arka plan (BG)
    editing_region_id: int = None  # Düzenleme Odağındaki bölgenin id'si; None: odak yok
    moving_region_id: int = None  # MOVE düğmesiyle taşınan bölge (boyutu kilitli)
    resizing_region_id: int = None  # RESIZE düğmesiyle boyutlandırılan bölge (merkezi kilitli)
    dragging_region_id: int = None  # önizlemede fareyle sürüklenen bölge

    # ---- Geçici etkileşim geri bildirimi (HUD halkaları, çubuk, renk tekeri) ----
    hover_point: tuple = None  # seçim halkasının yeri
    hover_progress: float = 0.0  # 0..1
    hover_exit: bool = False  # halka boşlukta doluyor: dolunca düzenleme odağından çıkılır
    toolbar_rects: tuple = ()  # odaktaki bölgenin çubuk düğmeleri (x1, y1, x2, y2)
    toolbar_hover: int = None  # parmağın üstündeki düğme
    toolbar_progress: float = 0.0  # 0..1
    toolbar_fired: int = None  # az önce tetiklenen düğme (bekleme süresince)
    framing_roi: tuple = None  # seçilmekte olan, henüz kaydedilmemiş bölge
    framing_progress: float = 0.0  # 0..1
    wheel_center: tuple = None  # None: renk tekeri kapalı
    wheel_pick: tuple = None  # seçilen rengin tekerlek merkezine göre konumu (dx, dy)
    hold_point: tuple = None  # tutarak tetiklenen komutun (OK, çift zafer) dolum halkası
    hold_progress: float = 0.0  # 0..1
    hold_label: str = ""  # yalnızca ASCII
    clear_point: tuple = None  # CLEAR ALL kırmızı dolum halkasının yeri
    clear_progress: float = 0.0  # 0..1

    # ---- Çalışma modu, kilit, fener ve ORB PASS ----
    gesture: Gesture = Gesture.NONE
    locked: bool = config.START_LOCKED
    lantern: bool = False  # El Feneri etkin (yalnızca LIGHTING)
    lantern_point: tuple = None  # feneri taşıyan elin avuç merkezi; el yoksa son yer
    lantern_disperse: bool = False  # son çıkış avuç açarak mı (ışık odaya dağılır) yoksa sessiz mi
    lantern_color: tuple = None  # (B, G, R) demet rengi; main her karede doldurur
    lantern_ring_point: tuple = None  # yumruğun etrafındaki toplanma halkası
    lantern_ring_progress: float = 0.0  # 0..1
    three_point: tuple = None  # THREE tutulurken dolum halkasının yeri
    three_progress: float = 0.0  # 0..1
    mode_switch: bool = False  # THREE tamamlandı; main modu değiştirip temizler
    orb_mode: bool = False  # Işık Paslaşma modu açık (T tuşu)
    orb_status: str = ""  # HUD kapsülündeki yazı (ASCII); mod kapalıysa boş

    @property
    def mode(self):
        return config.LIGHTS_OFF if self.lights_off else config.MODES[self.mode_index]

    def cycle_bokeh(self):
        """F tuşu: bir sonraki arka plan bulanıklığı kademesine geçer ve adını döndürür."""
        levels = list(config.BACKGROUND_BLUR)
        self.bokeh = levels[(levels.index(self.bokeh) + 1) % len(levels)]
        return self.bokeh

    def cycle_back_aura(self):
        """E tuşu: kişi arkası ses katmanının bir sonraki moduna geçer ve adını döndürür."""
        modes = config.BACK_AURA_MODES
        self.back_aura = modes[(modes.index(self.back_aura) + 1) % len(modes)]
        return self.back_aura

    def cycle_paint(self):
        """W tuşu: ışıkla çizimin bir sonraki moduna geçer ve adını döndürür."""
        modes = config.PAINT_MODES
        self.paint_mode = modes[(modes.index(self.paint_mode) + 1) % len(modes)]
        return self.paint_mode

    @property
    def painting(self):
        """İşaret parmağı şu an kalem mi (yalnızca LIGHTING; bölge taşınırken/boyutlanırken bekler)."""
        return self.paint_mode != "OFF" and not self.orb_mode and self.held_region_id is None

    @property
    def held_region_id(self):
        """MOVE ya da RESIZE modundaki bölgenin id'si (ikisi aynı anda açık olmaz); yoksa None."""
        return self.resizing_region_id if self.moving_region_id is None else self.moving_region_id

    @property
    def transforming_id(self):
        """Şu an elle ya da fareyle taşınan veya boyutlandırılan bölgenin id'si; yoksa None."""
        return self.dragging_region_id if self.held_region_id is None else self.held_region_id

    @property
    def editing(self):
        """Düzenleme odağındaki RegionState; yoksa None."""
        if self.editing_region_id is None:
            return None
        return next((r for r in self.regions if r.id == self.editing_region_id), None)

    @property
    def selected(self):
        """Düzenlenen RegionState; hedef arka plansa (BG) None."""
        idx = self.selected_region_idx
        return None if idx is None else self.regions[idx]

    @property
    def selected_region_id(self):
        """Düzenlenen bölgenin numarası; hedef arka plansa (BG) None."""
        region = self.selected
        return None if region is None else region.id
