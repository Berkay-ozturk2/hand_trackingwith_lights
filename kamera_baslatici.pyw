"""Kamera başlatıcı: terminal açmadan aynı klasördeki main.py'yi .venv ortamıyla çalıştırır.

"Kamera Baslat.bat" onu konsolsuz (pythonw) açar. Sanal ortam bu klasörde, yoksa bir üst
klasörde aranır. Uygulamanın çıktısı aynı klasördeki kamera_baslatici.log dosyasına yazılır;
uygulama hatayla kapanırsa son satırlar bir pencerede gösterilir. Son seçimler
launcher_prefs.json dosyasında saklanır.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

try:  # tkinter eksikse bile hata kutusu gösterilebilsin
    import tkinter as tk
    from tkinter import messagebox
    _IMPORT_ERROR = None
except Exception as _exc:  # noqa: BLE001
    _IMPORT_ERROR = _exc

APP_DIR = Path(__file__).resolve().parent
MAIN = APP_DIR / "main.py"
LOG_FILE = APP_DIR / "kamera_baslatici.log"
PREFS_FILE = APP_DIR / "launcher_prefs.json"
OLD_PREFS_FILE = APP_DIR.parent / "launcher_prefs.json"  # başlatıcının depo dışındaki eski yeri
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

BG = "#16181d"
CARD = "#20232a"
TEXT = "#e8e8ea"
MUTED = "#9aa0aa"
ACCENT = "#f2b544"
STOP = "#e5534b"
OK = "#57c27a"

# Seçenekler: (değer, ekrandaki yazı). İlk değer varsayılandır.
CAMERAS = ((0, "0 (varsayılan kamera)"), (1, "1"), (2, "2"), (3, "3"))
RESOLUTIONS = (("720p", "720p (1280x720)"), ("1080p", "1080p (1920x1080)"))
AUDIO_SOURCES = (("SYS", "Sistem Sesi (SYS)"), ("MIC", "Mikrofon (MIC)"))
NO_PRESET = 0
_ALLOWED = {
    "camera": [value for value, _ in CAMERAS],
    "resolution": [value for value, _ in RESOLUTIONS],
    "audio_source": [value for value, _ in AUDIO_SOURCES],
    "audio": [False, True],
    "preset": [NO_PRESET, 1, 2, 3, 4, 5],
    "virtual_cam": [False, True],
    "orb": [False, True],
}


# ---- Tk'den bağımsız yardımcılar ----

def clean_prefs(raw):
    """Eksik veya geçersiz tercihleri varsayılana çevirir."""
    raw = raw if isinstance(raw, dict) else {}
    result = {}
    for name, allowed in _ALLOWED.items():
        value = raw.get(name)
        valid = type(value) is type(allowed[0]) and value in allowed
        result[name] = value if valid else allowed[0]
    return result


def find_python(app_dir=APP_DIR):
    """Sanal ortamın Python'u: önce bu klasörün, yoksa üst klasörün .venv'i; ikisi de yoksa None."""
    for folder in (app_dir, app_dir.parent):
        python = folder / ".venv" / "Scripts" / "python.exe"
        if python.exists():
            return python
    return None


def prefs_source(path=PREFS_FILE, old=OLD_PREFS_FILE):
    """Okunacak tercih dosyası: yeni yerde henüz yoksa eskisi. İlk kayıttan sonra eskisi okunmaz."""
    return old if not path.exists() and old.exists() else path


def load_prefs(path=PREFS_FILE):
    """Son seçimler; dosya yoksa veya bozuksa sessizce varsayılanlar."""
    try:
        return clean_prefs(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError, RecursionError):
        return clean_prefs(None)


def save_prefs(prefs, path=PREFS_FILE):
    """Seçimleri yazar; yazılamazsa başlatmayı engellemez, False döner."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(clean_prefs(prefs), indent=2), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        return False
    return True


def build_command(python, script, prefs):
    """Seçimlerden main.py komutunu kurar."""
    command = [str(python), str(script), "--camera", str(prefs["camera"]),
               "--resolution", prefs["resolution"], "--audio-source", prefs["audio_source"]]
    if prefs["audio"]:
        command.append("--audio")
    if prefs["preset"] != NO_PRESET:
        command += ["--preset", str(prefs["preset"])]
    if prefs["virtual_cam"]:
        command.append("--virtual-cam")
    if prefs["orb"]:
        command.append("--orb")
    return command


def read_presets():
    """Uygulamanın preset yuvaları (presets.list_presets); okunamazsa boş liste."""
    if str(APP_DIR) not in sys.path:
        sys.path.append(str(APP_DIR))
    try:
        import presets
        return presets.list_presets()
    except Exception:  # noqa: BLE001  (preset okunamaması başlatıcıyı kapatmasın)
        return []


def preset_options(slots):
    """list_presets sonucundan seçenekler: önce "Yok", sonra beş yuva."""
    names = {entry["slot"]: entry["name"] for entry in slots if entry["filled"]}
    options = [(NO_PRESET, "Yok (Varsayılan)")]
    for slot in _ALLOWED["preset"][1:]:
        name = " ".join(names.get(slot, "(boş)").split())
        options.append((slot, f"{slot}: {name if len(name) <= 26 else name[:25] + '…'}"))
    return options


class Choice:
    """Koyu temalı açılır seçici: solda etiket, sağda menü."""

    def __init__(self, card, row, label, options, value):
        self.value = value
        tk.Label(card, text=label, font=("Segoe UI", 10), fg=MUTED, bg=CARD).grid(
            row=row, column=0, sticky="w", padx=(0, 12), pady=3)
        self.text = tk.StringVar()
        self.button = tk.OptionMenu(card, self.text, "")
        self.button.config(font=("Segoe UI", 10), width=24, anchor="w", fg=TEXT, bg=BG, bd=0,
                           activebackground=BG, activeforeground=ACCENT, highlightthickness=0,
                           relief="flat", cursor="hand2")
        self.button["menu"].config(font=("Segoe UI", 10), fg=TEXT, bg=BG, tearoff=0,
                                   activebackground=ACCENT, activeforeground=BG)
        self.button.grid(row=row, column=1, sticky="ew", pady=3)
        self.set_options(options)

    def set_options(self, options):
        """Listeyi yeniler, seçili değeri korur."""
        self.labels = dict(options)
        menu = self.button["menu"]
        menu.delete(0, "end")
        for value, label in options:
            menu.add_command(label=label, command=lambda value=value: self.select(value))
        self.select(self.value)

    def select(self, value):
        self.value = value
        self.text.set(self.labels[value])


class Launcher:
    def __init__(self, root):
        self.root = root
        self.proc = None
        self.log = None

        root.title("Kamera")
        root.configure(bg=BG)
        root.resizable(False, False)
        icon = APP_DIR / "kamera.ico"
        if icon.exists():
            try:
                root.iconbitmap(str(icon))
            except tk.TclError:
                pass

        frame = tk.Frame(root, bg=BG, padx=24, pady=20)
        frame.pack()
        tk.Label(frame, text="Kamera", font=("Segoe UI Semibold", 18), fg=TEXT, bg=BG).pack(anchor="w")
        tk.Label(frame, text="El hareketiyle sanal ortam ışığı", font=("Segoe UI", 10),
                 fg=MUTED, bg=BG).pack(anchor="w", pady=(0, 14))

        card = tk.Frame(frame, bg=CARD, padx=14, pady=10)
        card.pack(fill="x")
        card.columnconfigure(1, weight=1)
        prefs = load_prefs(prefs_source())
        self.choices = {
            name: Choice(card, row, label, options, prefs[name])
            for row, (name, label, options) in enumerate((
                ("camera", "Kamera", CAMERAS),
                ("resolution", "Çözünürlük", RESOLUTIONS),
                ("audio_source", "Ses Kaynağı", AUDIO_SOURCES),
                ("preset", "Başlangıç Sahnesi", preset_options(read_presets()))))}
        self.checks = {}
        for row, (name, text) in enumerate((
                ("audio", "Açılışta ses tepkisini aç"),
                ("virtual_cam", "Sanal kamerayı aç (OBS, Zoom, Teams)"),
                ("orb", "Işık Paslaşma modunda başla")), len(self.choices)):
            var = self.checks[name] = tk.BooleanVar(value=prefs[name])
            tk.Checkbutton(card, text=text, variable=var, font=("Segoe UI", 10), fg=TEXT, bg=CARD,
                           activebackground=CARD, activeforeground=TEXT, selectcolor=BG,
                           anchor="w", bd=0, highlightthickness=0).grid(
                row=row, column=0, columnspan=2, sticky="ew", pady=2)

        self.button = tk.Button(frame, text="Başlat", font=("Segoe UI Semibold", 12), width=22,
                                fg="#16181d", bg=ACCENT, activebackground="#ffd27a", bd=0,
                                cursor="hand2", command=self.toggle)
        self.button.pack(pady=(16, 8), ipady=6)
        self.status = tk.Label(frame, text="Hazır", font=("Segoe UI", 9), fg=MUTED, bg=BG)
        self.status.pack()
        tk.Label(frame, text="Kamera penceresinde ESC ile çıkabilirsin.", font=("Segoe UI", 8),
                 fg=MUTED, bg=BG).pack(pady=(6, 0))

        root.bind("<Return>", lambda _e: self.toggle())
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.check_setup()

    def prefs(self):
        """Ekrandaki seçimler."""
        return {**{name: choice.value for name, choice in self.choices.items()},
                **{name: var.get() for name, var in self.checks.items()}}

    # ---- Kurulum kontrolü ----

    def python(self):
        return find_python()

    def check_setup(self):
        if not MAIN.exists():
            self.set_status(f"main.py bulunamadı: {APP_DIR}", STOP)
            self.button.config(state="disabled")
        elif self.python() is None:
            self.set_status(".venv bulunamadı; önce sanal ortamı kur.", STOP)
            self.button.config(state="disabled")

    # ---- Başlat / durdur ----

    def toggle(self):
        if self.running():
            self.stop()
        else:
            self.start()

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        prefs = self.prefs()
        save_prefs(prefs)
        args = build_command(self.python(), MAIN, prefs)
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        try:
            self.log = open(LOG_FILE, "w", encoding="utf-8")
            self.proc = subprocess.Popen(args, cwd=str(APP_DIR), env=env, stdout=self.log,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         creationflags=NO_WINDOW)
        except OSError as exc:
            self.close_log()
            messagebox.showerror("Kamera", f"Uygulama başlatılamadı:\n{exc}")
            return
        self.button.config(text="Durdur", bg=STOP, activebackground="#ff7b74", fg="white")
        self.set_status("Çalışıyor… kamera penceresi birkaç saniye içinde açılır.", OK)
        self.root.after(500, self.watch)

    def stop(self):
        if self.running():
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.finish(stopped=True)

    def watch(self):
        if self.proc is None:
            return
        if self.running():
            self.root.after(500, self.watch)
            return
        self.finish(stopped=False)

    def finish(self, stopped):
        code = self.proc.returncode if self.proc is not None else 0
        self.proc = None
        self.close_log()
        self.choices["preset"].set_options(preset_options(read_presets()))  # yeni kaydedilen sahneler
        self.button.config(text="Başlat", bg=ACCENT, activebackground="#ffd27a", fg="#16181d")
        if stopped or code == 0:
            self.set_status("Kapandı. Tekrar başlatabilirsin.", MUTED)
            return
        self.set_status(f"Uygulama hata ile kapandı (kod {code}).", STOP)
        messagebox.showerror("Kamera", "Uygulama hata ile kapandı. Son satırlar:\n\n" + self.tail()
                             + f"\n\nTam kayıt: {LOG_FILE.name}")

    # ---- Yardımcılar ----

    def tail(self, lines=12):
        try:
            text = LOG_FILE.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except OSError:
            return "(kayıt okunamadı)"
        return "\n".join(text[-lines:]) or "(çıktı yok)"

    def close_log(self):
        if self.log is not None:
            self.log.close()
            self.log = None

    def set_status(self, text, color):
        self.status.config(text=text, fg=color)

    def on_close(self):
        if self.running():
            if not messagebox.askyesno("Kamera", "Kamera uygulaması çalışıyor. Onu da kapatayım mı?"):
                return
            self.stop()
        save_prefs(self.prefs())
        self.root.destroy()


def main():
    if _IMPORT_ERROR is not None:
        raise _IMPORT_ERROR
    root = tk.Tk()
    Launcher(root)
    root.mainloop()


def report_crash():
    """pythonw konsolsuz çalışır: başlatıcı açılamazsa hatayı dosyaya yazıp kutu içinde gösterir."""
    import traceback
    text = traceback.format_exc()
    try:
        (APP_DIR / "kamera_baslatici_hata.txt").write_text(text, encoding="utf-8")
    except OSError:
        pass
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, "Başlatıcı açılamadı:\n\n" + text[-1500:], "Kamera", 0x10)
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        report_crash()
        sys.exit(1)
