"""Tek kaynaklı klavye komut kaydı (CommandRegistry) ve yardım penceresi kısayol metinleri."""

from __future__ import annotations

from typing import Any, Callable, Iterable

ESC: int = 27
ENTER: int = 13
TAB: int = 9

# Yardım penceresi tuş satırları (ASCII; hud.py buradan okur).
ORB_KEY_HELP = (
    "C: orb color   L: grip toggle   X: clear all + arc + paint",
    "P: butterfly pose makes BUTTERFLY/FIREFLY/EMBERS/SNOW",
    "Q: plasma arc between two hands",
    "M: audio light   A: style   S: source SYS/MIC",
    "E: back aura OFF/AURA/SPECTRUM/WAVE (behind you)",
    "F: background blur OFF/SOFT/STRONG   G: two-color rim light",
    "F1-F5: load scene preset   Shift+F1-F5: save scene",
    "T: switch mode   V: virtual cam   B: record hands",
    "D: debug/skeleton   H: hide HUD   K/?: help   ESC: quit",
)

LIGHT_KEY_HELP = (
    "MOUSE on region: drag to move, corner/side handle to resize",
    "SHIFT+corner: keep ratio   CLICK on empty area: background",
    "WHEEL on region: resize   SHIFT+WHEEL: width   CTRL+WHEEL: height",
    "ARROWS: move region   SHIFT+ARROWS: width/height",
    "0: background   1-9: region   Tab: next target",
    "Z: delete region   R: clear all   U: undo",
    "M: audio light   A: style   S: source SYS/MIC",
    "E: back aura OFF/AURA/SPECTRUM/WAVE (behind you)",
    "F: background blur OFF/SOFT/STRONG   G: two-color rim light",
    "Q: plasma arc between two hands",
    "W: light paint OFF/FADE/HOLD   X: clear   U: undo stroke",
    "N: next light mode   +/-: brightness   O: lights off",
    "F1-F5: load scene preset   Shift+F1-F5: save scene",
    "L: lock   T: switch mode   V: virtual cam",
    "B: record hands   D: debug   H: hide HUD   K/?: help   ESC: quit",
    "ENTER/ESC while moving/resizing a region: place it",
)


def _key_codes(keys: str | int | Iterable[str | int]) -> tuple[int, ...]:
    """'dD', (TAB,), veya [ord('1')..ord('9')] girdilerini tam sayı tuş kodlarına çevirir."""
    if isinstance(keys, str):
        return tuple(ord(ch) for ch in keys)
    if isinstance(keys, int):
        return (keys,)
    return tuple(ord(k) if isinstance(k, str) else int(k) for k in keys)


class CommandRegistry:
    """Mod-farkındalı O(1) klavye komut dağıtıcısı ('any', 'orb', 'lighting')."""

    def __init__(self) -> None:
        self._tables: dict[str, dict[int, Callable[[], Any]]] = {"any": {}, "orb": {}, "lighting": {}}

    def register(self, keys: str | int | Iterable[str | int], handler: Callable[[], Any], mode: str = "any") -> None:
        """Verilen tuş kodlarını ilgili mod tablosuna bağlar."""
        table = self._tables[mode]
        for code in _key_codes(keys):
            table[code] = handler

    def dispatch(self, key: int, orb_mode: bool) -> bool:
        """Tuşu önce genel ('any'), yoksa aktif mod ('orb' / 'lighting') tablosunda çalıştırır."""
        handler = self._tables["any"].get(key)
        if handler is None:
            handler = self._tables["orb" if orb_mode else "lighting"].get(key)
        if handler is None:
            return False
        handler()
        return True


def build_command_registry(app: Any) -> CommandRegistry:
    """AppController için tüm klavye kısayollarını deklaratif olarak kaydeder."""
    reg = CommandRegistry()

    # Genel komutlar (LIGHTING ve ORB_PASS ortak)
    reg.register("dD", app.toggle_skeleton)
    reg.register("hH", app.toggle_hud)
    reg.register("kK?", app.toggle_help)
    reg.register("eE", app.cycle_back_aura)
    reg.register("qQ", app.toggle_plasma)
    reg.register("fF", app.cycle_bokeh)
    reg.register("gG", app.toggle_split_rim)
    reg.register("mM", app.toggle_audio)
    reg.register("sS", app.toggle_audio_source)
    reg.register("aA", app.cycle_audio_style)
    reg.register("bB", app.toggle_recorder)
    reg.register("tT", app.toggle_orb_mode)
    reg.register("vV", app.toggle_vcam)

    # ORB_PASS komutları (aydınlatma tuşları kesin biçimde izole edilir)
    reg.register("cC", app.orb.cycle_color, mode="orb")
    reg.register("pP", app.cycle_particle_theme, mode="orb")
    reg.register("xX", app.clear_orb_scene, mode="orb")
    reg.register("lL", app.orb.toggle_grip, mode="orb")

    # LIGHTING komutları
    reg.register("nN", app.machine.cycle_mode, mode="lighting")
    reg.register("+=", lambda: app.machine.adjust_dimmer(0.10), mode="lighting")
    reg.register("-_", lambda: app.machine.adjust_dimmer(-0.10), mode="lighting")
    reg.register("wW", app.cycle_paint, mode="lighting")
    reg.register("xX", app.clear_paint_if_painting, mode="lighting")
    reg.register("oO", app.machine.toggle_lights, mode="lighting")
    reg.register("lL", app.machine.toggle_lock, mode="lighting")
    reg.register(TAB, app.machine.cycle_region, mode="lighting")
    reg.register("0", app.machine.select_background, mode="lighting")
    for digit in range(1, 10):
        reg.register(str(digit), lambda n=digit: app.machine.select_region(n), mode="lighting")
    reg.register("zZ", app.machine.delete_region, mode="lighting")
    reg.register("rR", app.machine.clear_rois, mode="lighting")
    reg.register("uU", app.undo_lighting, mode="lighting")

    return reg
