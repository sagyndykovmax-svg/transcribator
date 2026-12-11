"""
Desktop transcriber for Windows: same engines as the Telegram bot, no 20 MB limit.
Drop audio/video files in, pick a mode, get "<name> - расшифровка.txt" next to each file.

    .venv\\Scripts\\pythonw.exe desktop.py
"""

import json
import os
import queue
import re
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import requests
from tkinterdnd2 import DND_FILES, TkinterDnD

from transcribator import GeminiQuotaError, find_ffmpeg, transcribe

if os.name == "nt":
    # without this every ffmpeg call flashes a console window under pythonw
    _run = subprocess.run
    subprocess.run = lambda *a, **kw: _run(
        *a, **{"creationflags": subprocess.CREATE_NO_WINDOW, **kw})

SETTINGS = Path.home() / ".transcribator.json"
MEDIA_EXT = {".mp3", ".m4a", ".ogg", ".opus", ".oga", ".wav", ".flac", ".aac", ".wma",
             ".amr", ".mp4", ".mov", ".mkv", ".webm", ".avi", ".3gp", ".m4v"}
MEDIA_TYPES = [("Аудио и видео", " ".join(f"*{e}" for e in sorted(MEDIA_EXT))),
               ("Все файлы", "*.*")]
# ru-RU / en-US suit all engines: Groq takes the "ru" part, Gemini and SpeechKit the full code
MODES = {"Авто": "auto", "Русский": "ru-RU", "English": "en-US",
         "Кыргызский и смесь": "ky"}
MODE_HINTS = {
    "auto": "Сам определяет язык: русский, английский и ещё около 100 языков. Быстро, "
            "~1 с на минуту записи. Язык один на всю запись, по первым секундам: "
            "если языки смешаны, выберите «Кыргызский и смесь».",
    "ru-RU": "Вся запись распознаётся как русская. Для одноязычных записей: надёжнее "
             "«Авто», если в начале звучит другой язык или сильный акцент.",
    "en-US": "Вся запись распознаётся как английская: звонки, лекции, интервью. "
             "Для одноязычных записей: надёжнее «Авто», если в начале звучит русский.",
    "ky": "Кыргызский, русский и английский вперемешку — каждый кусок на своём языке "
          "(Gemini). Медленнее (~20 с на минуту), бесплатно — около часа записей в день.",
}

THEMES = {"Как в Windows": "system", "Светлая": "light", "Тёмная": "dark"}
ACCENT = ("#2563eb", "#3b82f6")
MUTED = ("#6b7280", "#9ca3af")
CARD = ("#ffffff", "#1f2937")
CARD_ACTIVE = ("#eff6ff", "#1e3a5f")
BG = ("#f3f4f6", "#111827")
OK = ("#15803d", "#4ade80")
ERR = ("#b91c1c", "#f87171")


def check_groq(key: str) -> bool:
    r = requests.get("https://api.groq.com/openai/v1/models",
                     headers={"Authorization": f"Bearer {key}"}, timeout=20)
    return r.status_code == 200


def check_gemini(key: str) -> bool:
    r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                     headers={"x-goog-api-key": key}, params={"pageSize": 1}, timeout=20)
    return r.status_code == 200


PROVIDERS = [
    {"env": "GROQ_API_KEY", "name": "Groq — Whisper",
     "about": "Бесплатно. Русский, английский и ещё около 100 языков, тайм-коды к фразам. "
              "Кыргызский не понимает.",
     "url": "https://console.groq.com/keys", "check": check_groq,
     "steps": ["Нажмите «Открыть сайт» — откроется сайт Groq.",
               "Войдите через Google-аккаунт или почту. Это бесплатно.",
               "Нажмите «Create API Key», введите любое название (например, «Транскрибатор»).",
               "Скопируйте появившийся ключ и вставьте в поле выше. "
               "Сайт показывает ключ один раз — если закрыли окно, просто создайте новый.",
               "Нажмите «Проверить», затем «Сохранить»."]},
    {"env": "GEMINI_API_KEY", "name": "Google Gemini",
     "about": "Бесплатно, с дневным лимитом (около часа кыргызских записей в день). "
              "Нужен для кыргызского и записей со смесью языков, а ещё подстраховывает Groq.",
     "url": "https://aistudio.google.com/apikey", "check": check_gemini,
     "steps": ["Нажмите «Открыть сайт» — откроется Google AI Studio.",
               "Войдите в свой Google-аккаунт (тот же, что для Gmail или YouTube).",
               "Нажмите «Create API key» («Создать ключ»). Если спросят про проект — "
               "согласитесь создать новый.",
               "Скопируйте ключ и вставьте в поле выше.",
               "Нажмите «Проверить», затем «Сохранить»."]},
    {"env": "YANDEX_API_KEY", "name": "Yandex SpeechKit (необязательно)",
     "about": "Платный, через Yandex Cloud. Последний запасной вариант для русского, "
              "без тайм-кодов. Кыргызский не понимает.",
     "url": "https://console.yandex.cloud/", "check": None,
     "steps": ["Этот сервис платный и нужен редко — можно пропустить.",
               "Если нужен: в консоли Yandex Cloud создайте сервисный аккаунт с ролью "
               "для SpeechKit и API-ключ для него, затем вставьте ключ в поле выше."]},
]


WHAT_IS_KEY = (
    "Программа сама не распознаёт речь: она отправляет запись в интернет-сервис "
    "(Groq или Google), а он возвращает текст. Ключ API — это ваш личный пропуск к такому "
    "сервису: длинная строка из букв и цифр. По ней сервис понимает, что запрос от вас, "
    "и считает ваш бесплатный лимит.\n\n"
    "• Ключи Groq и Gemini бесплатные, для бесплатного тарифа банковская карта не нужна.\n"
    "• Получить ключ — 2–3 минуты: нажмите «Как получить?» у нужного сервиса.\n"
    "• Не пересылайте свой ключ другим: по нему тратится ваш лимит. "
    "Если ключ случайно попал к кому-то, удалите его на сайте сервиса и создайте новый.\n"
    "• С чего начать: ключ Groq — для русского и других языков, ключ Gemini — для кыргызского."
)


def apply_keys(keys: dict):
    """Keys saved in the app override .env; an emptied field removes the key."""
    for p in PROVIDERS:
        value = (keys.get(p["env"]) or "").strip()
        if p["env"] in keys:
            if value:
                os.environ[p["env"]] = value
            else:
                os.environ.pop(p["env"], None)


class KeysDialog(ctk.CTkToplevel):
    def __init__(self, app: "App", first_run: bool = False):
        super().__init__(app.root)
        self.app = app
        self.title("Ключи API")
        self.geometry("660x680")
        self.resizable(False, True)
        self.configure(fg_color=BG)
        self.transient(app.root)
        self.entries: dict[str, ctk.CTkEntry] = {}
        self.badges: dict[str, ctk.CTkLabel] = {}

        intro = ("Добро пожаловать! Чтобы распознавать записи, нужен хотя бы один ключ. "
                 "Ниже объяснено, что это такое и как его получить — это бесплатно."
                 if first_run else
                 "Ключи бесплатных сервисов распознавания речи. "
                 "У каждого пользователя свой ключ.")
        ctk.CTkLabel(self, text="Ключи API", font=app.font_title).pack(
            anchor="w", padx=20, pady=(16, 2))
        ctk.CTkLabel(self, text=intro, text_color=MUTED, font=app.font_small,
                     wraplength=590, justify="left").pack(anchor="w", padx=20, pady=(0, 6))

        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.pack(fill="x", padx=20, pady=(6, 16), side="bottom")
        body = ctk.CTkScrollableFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=8)

        explain = ctk.CTkFrame(body, fg_color=CARD_ACTIVE, corner_radius=12)
        explain.pack(fill="x", padx=12, pady=6)
        explain_text = ctk.CTkLabel(explain, text=WHAT_IS_KEY, font=app.font_small,
                                    wraplength=560, justify="left", anchor="w")
        explain_btn = ctk.CTkButton(explain, text="", font=app.font_bold, anchor="w",
                                    fg_color="transparent", text_color=ACCENT,
                                    hover_color=CARD_ACTIVE)
        explain_btn.pack(fill="x", padx=6, pady=4)

        def toggle_explain(show=None):
            show = not explain_text.winfo_ismapped() if show is None else show
            explain_btn.configure(text=("▾  " if show else "▸  ") + "Что такое ключ API?")
            if show:
                explain_text.pack(fill="x", padx=14, pady=(0, 12))
            else:
                explain_text.pack_forget()
        explain_btn.configure(command=toggle_explain)
        toggle_explain(first_run)

        for p in PROVIDERS:
            card = ctk.CTkFrame(body, fg_color=CARD, corner_radius=12)
            card.pack(fill="x", padx=12, pady=6)
            card.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(card, text=p["name"], font=app.font_bold, anchor="w").grid(
                row=0, column=0, sticky="w", padx=14, pady=(10, 0))
            badge = ctk.CTkLabel(card, text="", font=app.font_small)
            badge.grid(row=0, column=1, columnspan=2, sticky="e", padx=14, pady=(10, 0))
            self.badges[p["env"]] = badge
            ctk.CTkLabel(card, text=p["about"], text_color=MUTED, font=app.font_small,
                         anchor="w", justify="left", wraplength=560).grid(
                row=1, column=0, columnspan=3, sticky="ew", padx=14)
            entry = ctk.CTkEntry(card, show="•", font=app.font,
                                 placeholder_text="вставьте ключ сюда")
            entry.grid(row=2, column=0, sticky="ew", padx=(14, 6), pady=8)
            if os.getenv(p["env"]):
                entry.insert(0, os.environ[p["env"]])
            self.entries[p["env"]] = entry
            eye = ctk.CTkButton(card, text="Показать", width=84, font=app.font_small,
                                fg_color="transparent", border_width=1,
                                text_color=("#111827", "#e5e7eb"),
                                border_color=("#cbd5e1", "#4b5563"))
            eye.configure(command=lambda e=entry, b=eye: self.toggle_show(e, b))
            eye.grid(row=2, column=1, padx=(0, 6))
            check = ctk.CTkButton(card, text="Проверить", width=96, font=app.font_small,
                                  fg_color=ACCENT,
                                  state="normal" if p["check"] else "disabled")
            check.configure(command=lambda prov=p: self.check(prov))
            check.grid(row=2, column=2, padx=(0, 14))
            links = ctk.CTkFrame(card, fg_color="transparent")
            links.grid(row=3, column=0, columnspan=3, sticky="w", padx=14, pady=(0, 10))
            steps = ctk.CTkLabel(
                card, font=app.font_small, justify="left", anchor="w", wraplength=560,
                text="\n".join(f"{i}. {t}" for i, t in enumerate(p["steps"], 1)))
            how = ctk.CTkLabel(links, text="Как получить?", text_color=ACCENT,
                               font=app.font_small, cursor="hand2")
            how.pack(side="left")
            how.bind("<Button-1>", lambda _e, st=steps: self.toggle_steps(st))
            site = ctk.CTkLabel(links, text="Открыть сайт →", text_color=ACCENT,
                                font=app.font_small, cursor="hand2")
            site.pack(side="left", padx=16)
            site.bind("<Button-1>", lambda _e, u=p["url"]: webbrowser.open(u))
            self.set_badge(p["env"], "задан" if os.getenv(p["env"]) else "не задан", MUTED)

        ctk.CTkLabel(bottom, text="Ключи хранятся только на этом компьютере,\n"
                                  "в вашем профиле Windows.",
                     text_color=MUTED, font=app.font_small, justify="left").pack(side="left")
        ctk.CTkButton(bottom, text="Сохранить", font=app.font_bold, fg_color=ACCENT,
                      height=36, command=self.save).pack(side="right")
        ctk.CTkButton(bottom, text="Отмена", font=app.font, height=36, fg_color="transparent",
                      border_width=1, text_color=("#111827", "#e5e7eb"),
                      border_color=("#cbd5e1", "#4b5563"),
                      command=self.destroy).pack(side="right", padx=8)

        self.after(150, self.focus_on_top)

    def focus_on_top(self):
        self.lift()
        self.focus_force()
        self.grab_set()

    def toggle_steps(self, steps: ctk.CTkLabel):
        if steps.winfo_ismapped():
            steps.grid_forget()
        else:
            steps.grid(row=4, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 12))

    def toggle_show(self, entry, button):
        hidden = entry.cget("show") == "•"
        entry.configure(show="" if hidden else "•")
        button.configure(text="Скрыть" if hidden else "Показать")

    def set_badge(self, env: str, text: str, color):
        self.badges[env].configure(text=text, text_color=color)

    def check(self, provider: dict):
        key = self.entries[provider["env"]].get().strip()
        if not key:
            self.set_badge(provider["env"], "сначала вставьте ключ", ERR)
            return
        self.set_badge(provider["env"], "проверяю…", MUTED)

        def run():
            try:
                ok = provider["check"](key)
                result = ("✓ ключ работает", OK) if ok else ("✗ ключ не подошёл", ERR)
            except requests.RequestException:
                result = ("нет связи с сервисом", ERR)
            self.after(0, lambda: self.winfo_exists() and self.set_badge(provider["env"], *result))
        threading.Thread(target=run, daemon=True).start()

    def save(self):
        keys = {env: e.get().strip() for env, e in self.entries.items()}
        apply_keys(keys)
        self.app.keys = keys
        self.app.save_settings()
        self.app.on_mode(self.app.mode.get())
        self.destroy()


def output_path(src: str) -> Path:
    p = Path(src)
    return p.with_name(f"{p.stem} - расшифровка.txt")


def probe_duration(path: str) -> float | None:
    """Read the duration from the container header (fast, no decoding)."""
    try:
        err = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", path],
                             capture_output=True, text=True,
                             encoding="utf-8", errors="replace").stderr
    except Exception:
        return None
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else None


def human_duration(sec: float | None) -> str:
    if sec is None:
        return "—"
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h} ч {m:02d} мин" if h else (f"{m} мин {s:02d} с" if m else f"{s} с")


def human_size(n: int) -> str:
    return f"{n / 1024 / 1024:.1f} МБ" if n >= 1024 * 1024 else f"{n // 1024} КБ"


class Window(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self):
        super().__init__()
        self.TkdndVersion = TkinterDnD._require(self)


class FileRow(ctk.CTkFrame):
    def __init__(self, master, app: "App", path: str):
        super().__init__(master, fg_color=CARD, corner_radius=10)
        self.app, self.path = app, path
        self.state_name = "waiting"  # waiting | running | done | error
        self.duration: float | None = None

        self.grid_columnconfigure(0, weight=1)
        self.name = ctk.CTkLabel(self, text=os.path.basename(path), anchor="w",
                                 font=app.font_bold)
        self.name.grid(row=0, column=0, sticky="ew", padx=(14, 6), pady=(10, 0))
        self.meta = ctk.CTkLabel(self, text=human_size(os.path.getsize(path)),
                                 anchor="w", text_color=MUTED, font=app.font_small)
        self.meta.grid(row=1, column=0, sticky="ew", padx=(14, 6))
        self.status = ctk.CTkLabel(self, text="ждёт", anchor="e", text_color=MUTED,
                                   font=app.font_small)
        self.status.grid(row=0, column=1, rowspan=2, padx=6)
        self.remove_btn = ctk.CTkButton(self, text="✕", width=30, height=30,
                                        fg_color="transparent", text_color=MUTED,
                                        hover_color=("#e5e7eb", "#374151"),
                                        command=lambda: app.remove(self))
        self.remove_btn.grid(row=0, column=2, rowspan=2, padx=(0, 10))
        self.bar = ctk.CTkProgressBar(self, height=4, progress_color=ACCENT)
        self.bar.set(0)
        self.bar.grid(row=2, column=0, columnspan=3, sticky="ew", padx=14, pady=(6, 10))
        self.bar.grid_remove()

        for w in (self, self.name, self.meta, self.status):
            w.bind("<Button-1>", lambda _e: app.select(self))
            w.bind("<Double-Button-1>", lambda _e: self.open_result())

    def set_duration(self, sec: float | None):
        self.duration = sec
        self.meta.configure(text=f"{human_duration(sec)} · {human_size(os.path.getsize(self.path))}")

    def set_state(self, state: str, text: str, color=MUTED):
        self.state_name = state
        self.status.configure(text=text, text_color=color)
        self.remove_btn.configure(state="disabled" if state == "running" else "normal")
        if state == "running":
            self.bar.grid()
            self.bar.configure(mode="indeterminate")
            self.bar.start()
        else:
            self.bar.stop()
            self.bar.grid_remove()

    def set_progress(self, done: int, total: int):
        self.bar.stop()
        self.bar.configure(mode="determinate")
        self.bar.set(done / total)

    def highlight(self, on: bool):
        self.configure(fg_color=CARD_ACTIVE if on else CARD)

    def open_result(self):
        out = output_path(self.path)
        if out.exists():
            os.startfile(out)


class App:
    def __init__(self, root: Window):
        self.root = root
        self.events: queue.Queue = queue.Queue()
        self.rows: list[FileRow] = []
        self.selected: FileRow | None = None
        self.busy = False
        self.stop_requested = False
        settings = self.load_settings()
        self.keys: dict = settings.get("keys", {})
        self.theme = settings.get("theme", "system")
        ctk.set_appearance_mode(self.theme)
        apply_keys(self.keys)

        self.font = ctk.CTkFont(family="Segoe UI", size=13)
        self.font_small = ctk.CTkFont(family="Segoe UI", size=12)
        self.font_bold = ctk.CTkFont(family="Segoe UI", size=13, weight="bold")
        self.font_title = ctk.CTkFont(family="Segoe UI", size=22, weight="bold")

        root.title("Транскрибатор")
        root.geometry(settings.get("geometry", "1100x680"))
        root.minsize(860, 520)
        root.configure(fg_color=BG)
        root.grid_columnconfigure(0, weight=3, uniform="c")
        root.grid_columnconfigure(1, weight=2, uniform="c")
        root.grid_rowconfigure(1, weight=1)

        # header
        head = ctk.CTkFrame(root, fg_color="transparent")
        head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(16, 8))
        ctk.CTkLabel(head, text="Транскрибатор", font=self.font_title).pack(side="left")
        ctk.CTkLabel(head, text="  аудио и видео → текст с тайм-кодами",
                     text_color=MUTED, font=self.font).pack(side="left", pady=(6, 0))
        ctk.CTkButton(head, text="⚙  Ключи API", font=self.font, width=120, height=32,
                      fg_color="transparent", border_width=1,
                      text_color=("#111827", "#e5e7eb"), border_color=("#cbd5e1", "#4b5563"),
                      command=self.open_keys).pack(side="right")
        self.theme_menu = ctk.CTkOptionMenu(
            head, values=list(THEMES), font=self.font, dropdown_font=self.font,
            width=150, height=32, command=self.on_theme, fg_color=CARD,
            button_color=CARD, button_hover_color=("#e5e7eb", "#374151"),
            text_color=("#111827", "#e5e7eb"))
        self.theme_menu.set(next((k for k, v in THEMES.items() if v == self.theme),
                                 "Как в Windows"))
        self.theme_menu.pack(side="right", padx=10)
        ctk.CTkLabel(head, text="Тема:", text_color=MUTED, font=self.font).pack(side="right")

        # left column: mode, drop zone, files, actions
        left = ctk.CTkFrame(root, fg_color="transparent")
        left.grid(row=1, column=0, sticky="nsew", padx=(20, 10), pady=(0, 16))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(2, weight=1)

        mode_box = ctk.CTkFrame(left, fg_color=CARD, corner_radius=12)
        mode_box.grid(row=0, column=0, sticky="ew")
        mode_box.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(mode_box, text="Язык записи", font=self.font_bold).grid(
            row=0, column=0, padx=14, pady=(12, 4), sticky="w")
        start_mode = settings.get("mode", "auto")
        self.mode = ctk.CTkSegmentedButton(
            mode_box, values=list(MODES), font=self.font, command=self.on_mode,
            selected_color=ACCENT, selected_hover_color=ACCENT,
            unselected_color=("#6b7280", "#374151"),
            unselected_hover_color=("#4b5563", "#4b5563"))
        self.mode.set(next((k for k, v in MODES.items() if v == start_mode), "Авто"))
        self.mode.grid(row=0, column=1, padx=14, pady=(12, 4), sticky="e")
        self.mode_hint = ctk.CTkLabel(mode_box, text="", text_color=MUTED, anchor="w",
                                      justify="left", font=self.font_small, wraplength=560)
        self.mode_hint.grid(row=1, column=0, columnspan=2, padx=14, pady=(0, 12), sticky="ew")
        self.on_mode(self.mode.get())

        self.drop = ctk.CTkFrame(left, fg_color=CARD, corner_radius=12, border_width=2,
                                 border_color=("#cbd5e1", "#374151"), height=96)
        self.drop.grid(row=1, column=0, sticky="ew", pady=12)
        self.drop.grid_propagate(False)
        self.drop.grid_columnconfigure(0, weight=1)
        self.drop.grid_rowconfigure((0, 1), weight=1)
        self.drop_title = ctk.CTkLabel(self.drop, text="Перетащите сюда аудио или видео",
                                       font=self.font_bold)
        self.drop_title.grid(row=0, column=0, sticky="s")
        self.drop_sub = ctk.CTkLabel(self.drop, text="или нажмите, чтобы выбрать файлы · "
                                                     "без ограничения размера",
                                     text_color=MUTED, font=self.font_small)
        self.drop_sub.grid(row=1, column=0, sticky="n")
        for w in (self.drop, self.drop_title, self.drop_sub):
            w.bind("<Button-1>", lambda _e: self.pick_files())
            w.configure(cursor="hand2")
        root.drop_target_register(DND_FILES)
        root.dnd_bind("<<DropEnter>>", lambda e: self.drop_hover(True) or e.action)
        root.dnd_bind("<<DropLeave>>", lambda e: self.drop_hover(False) or e.action)
        root.dnd_bind("<<Drop>>", self.on_drop)

        self.list = ctk.CTkScrollableFrame(left, fg_color="transparent")
        self.list.grid(row=2, column=0, sticky="nsew")
        self.list.grid_columnconfigure(0, weight=1)
        self.empty = ctk.CTkLabel(self.list, text="Файлов пока нет", text_color=MUTED,
                                  font=self.font)
        self.empty.grid(row=0, column=0, pady=30)

        actions = ctk.CTkFrame(left, fg_color="transparent")
        actions.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        self.summary = ctk.CTkLabel(actions, text="", text_color=MUTED, font=self.font_small)
        self.summary.pack(side="left")
        self.go = ctk.CTkButton(actions, text="Транскрибировать", height=40, width=200,
                                font=self.font_bold, fg_color=ACCENT, command=self.toggle)
        self.go.pack(side="right")
        self.clear_btn = ctk.CTkButton(actions, text="Убрать готовые", height=40,
                                       fg_color="transparent", border_width=1,
                                       text_color=("#111827", "#e5e7eb"),
                                       border_color=("#cbd5e1", "#4b5563"),
                                       font=self.font, command=self.clear_done)
        self.clear_btn.pack(side="right", padx=10)

        # right column: result preview
        right = ctk.CTkFrame(root, fg_color=CARD, corner_radius=12)
        right.grid(row=1, column=1, sticky="nsew", padx=(10, 20), pady=(0, 16))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        self.preview_title = ctk.CTkLabel(right, text="Результат", font=self.font_bold,
                                          anchor="w")
        self.preview_title.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 6))
        self.preview = ctk.CTkTextbox(right, font=self.font, wrap="word",
                                      fg_color=("#f9fafb", "#111827"), corner_radius=8)
        self.preview.grid(row=1, column=0, sticky="nsew", padx=14)
        self.show_text("Выберите готовый файл слева, чтобы увидеть текст.")
        buttons = ctk.CTkFrame(right, fg_color="transparent")
        buttons.grid(row=2, column=0, sticky="ew", padx=14, pady=12)
        buttons.grid_columnconfigure((0, 1, 2), weight=1, uniform="b")
        self.copy_btn = ctk.CTkButton(buttons, text="Копировать текст", font=self.font,
                                      fg_color=ACCENT, command=self.copy_text)
        self.copy_btn.grid(row=0, column=0, sticky="ew")
        self.open_btn = ctk.CTkButton(buttons, text="Открыть файл", font=self.font,
                                      fg_color="transparent", border_width=1,
                                      text_color=("#111827", "#e5e7eb"),
                                      border_color=("#cbd5e1", "#4b5563"),
                                      command=lambda: self.selected and self.selected.open_result())
        self.open_btn.grid(row=0, column=1, sticky="ew", padx=8)
        self.folder_btn = ctk.CTkButton(buttons, text="В папке", font=self.font,
                                        fg_color="transparent", border_width=1,
                                        text_color=("#111827", "#e5e7eb"),
                                        border_color=("#cbd5e1", "#4b5563"),
                                        command=self.show_in_folder)
        self.folder_btn.grid(row=0, column=2, sticky="ew")
        self.update_preview_buttons()

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        if not any(os.getenv(p["env"]) for p in PROVIDERS):
            root.after(400, lambda: self.open_keys(first_run=True))
        root.after(150, self.poll)
        self.refresh_summary()

    # ---------- settings ----------
    def load_settings(self) -> dict:
        try:
            return json.loads(SETTINGS.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def save_settings(self):
        data = {"mode": MODES[self.mode.get()], "geometry": self.root.geometry(),
                "theme": self.theme,
                "keys": self.keys}
        try:
            SETTINGS.write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            pass

    def on_close(self):
        if self.busy and not messagebox.askyesno(
                "Транскрибатор", "Идёт распознавание. Закрыть программу и прервать его?"):
            return
        self.save_settings()
        self.root.destroy()

    # ---------- files ----------
    def on_theme(self, label: str):
        self.theme = THEMES[label]
        ctk.set_appearance_mode(self.theme)
        self.save_settings()

    def open_keys(self, first_run: bool = False):
        if self.busy:
            messagebox.showinfo("Транскрибатор", "Дождитесь окончания распознавания.")
            return
        KeysDialog(self, first_run)

    def missing_key(self, lang: str) -> str | None:
        if lang == "ky" and not os.getenv("GEMINI_API_KEY"):
            return "Для режима «Кыргызский и смесь» нужен ключ Gemini."
        if lang != "ky" and not any(os.getenv(p["env"]) for p in PROVIDERS):
            return "Нужен хотя бы один ключ, например Groq."
        return None

    def on_mode(self, label: str):
        lang = MODES[label]
        missing = self.missing_key(lang)
        self.mode_hint.configure(
            text=f"{missing} Нажмите «Ключи API» вверху." if missing else MODE_HINTS[lang],
            text_color=ERR if missing else MUTED)

    def drop_hover(self, on: bool):
        self.drop.configure(border_color=ACCENT if on else ("#cbd5e1", "#374151"))

    def on_drop(self, event):
        self.drop_hover(False)
        self.add_paths(self.root.tk.splitlist(event.data))
        return event.action

    def pick_files(self):
        self.add_paths(filedialog.askopenfilenames(title="Выберите записи",
                                                   filetypes=MEDIA_TYPES))

    def add_paths(self, paths):
        known = {r.path for r in self.rows}
        skipped = []
        for p in paths:
            p = os.path.normpath(p)
            if os.path.isdir(p):
                inner = [os.path.join(p, f) for f in sorted(os.listdir(p))]
                self.add_paths([f for f in inner if Path(f).suffix.lower() in MEDIA_EXT])
                continue
            if p in known or not os.path.isfile(p):
                continue
            if Path(p).suffix.lower() not in MEDIA_EXT:
                skipped.append(os.path.basename(p))
                continue
            row = FileRow(self.list, self, p)
            self.rows.append(row)
            known.add(p)
            if output_path(p).exists():
                row.set_state("done", "готово ✓", OK)
            threading.Thread(target=lambda r=row: self.events.put(
                ("duration", r, probe_duration(r.path))), daemon=True).start()
        if skipped:
            messagebox.showinfo("Транскрибатор", "Не аудио и не видео, пропущено:\n"
                                + "\n".join(skipped[:10]))
        self.relayout()

    def relayout(self):
        for i, row in enumerate(self.rows):
            row.grid(row=i, column=0, sticky="ew", pady=(0, 8))
        if self.rows:
            self.empty.grid_remove()
        else:
            self.empty.grid()
        self.refresh_summary()

    def remove(self, row: FileRow):
        if row.state_name == "running":
            return
        if self.selected is row:
            self.selected = None
            self.show_text("Выберите готовый файл слева, чтобы увидеть текст.")
        self.rows.remove(row)
        row.destroy()
        self.relayout()

    def clear_done(self):
        for row in [r for r in self.rows if r.state_name == "done"]:
            self.remove(row)

    def refresh_summary(self):
        todo = [r for r in self.rows if r.state_name in ("waiting", "error")]
        known = [r.duration for r in todo if r.duration]
        text = f"Файлов: {len(self.rows)}"
        if todo:
            text += f" · к обработке: {len(todo)}"
            if known:
                text += f" ({human_duration(sum(known))})"
        self.summary.configure(text=text if self.rows else "")
        self.go.configure(state="normal" if (todo or self.busy) else "disabled")

    # ---------- preview ----------
    def select(self, row: FileRow):
        if self.selected and self.selected.winfo_exists():
            self.selected.highlight(False)
        self.selected = row
        row.highlight(True)
        out = output_path(row.path)
        self.preview_title.configure(text=os.path.basename(row.path))
        if out.exists():
            self.show_text(out.read_text(encoding="utf-8"))
        elif row.state_name == "running":
            self.show_text("Распознаётся…")
        elif row.state_name == "error":
            self.show_text(getattr(row, "error", row.status.cget("text")))
        else:
            self.show_text("Текст появится здесь после распознавания.")
        self.update_preview_buttons()

    def show_text(self, text: str):
        self.preview.configure(state="normal")
        self.preview.delete("1.0", "end")
        self.preview.insert("1.0", text)
        self.preview.configure(state="disabled")

    def update_preview_buttons(self):
        ready = bool(self.selected and output_path(self.selected.path).exists())
        for b in (self.copy_btn, self.open_btn, self.folder_btn):
            b.configure(state="normal" if ready else "disabled")

    def copy_text(self):
        if not self.selected:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(output_path(self.selected.path).read_text(encoding="utf-8"))
        self.copy_btn.configure(text="Скопировано ✓")
        self.root.after(1500, lambda: self.copy_btn.configure(text="Копировать текст"))

    def show_in_folder(self):
        if self.selected:
            subprocess.Popen(["explorer", "/select,", str(output_path(self.selected.path))])

    # ---------- work ----------
    def toggle(self):
        if self.busy:
            self.stop_requested = True
            self.go.configure(text="Остановлю после текущего…", state="disabled")
            return
        jobs = [r for r in self.rows if r.state_name in ("waiting", "error")]
        if not jobs:
            return
        lang = MODES[self.mode.get()]
        if self.missing_key(lang):
            self.open_keys()
            return
        self.busy, self.stop_requested = True, False
        self.mode.configure(state="disabled")
        self.go.configure(text="Остановить", fg_color=("#dc2626", "#ef4444"),
                          hover_color=("#b91c1c", "#dc2626"))
        for r in jobs:
            r.set_state("waiting", "в очереди")
        self.save_settings()
        threading.Thread(target=self.work, args=(jobs, lang), daemon=True).start()

    def work(self, jobs: list[FileRow], lang: str):
        for row in jobs:
            if self.stop_requested:
                break
            self.events.put(("state", row, "running", "распознаю…", MUTED))
            started = time.time()
            try:
                text = transcribe(
                    row.path, lang=lang, api_key=os.getenv("YANDEX_API_KEY") or "",
                    verbose=False,
                    progress=lambda d, t, r=row: self.events.put(("progress", r, d, t)))
            except GeminiQuotaError:
                self.events.put(("state", row, "error", "лимит Gemini исчерпан", ERR))
                self.events.put(("quota",))
                break
            except Exception as e:
                msg = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
                if "401" in msg or "invalid_api_key" in msg or "API_KEY_INVALID" in msg:
                    msg = "Ключ API не подошёл. Откройте «Ключи API» и нажмите «Проверить»."
                elif isinstance(e, (requests.ConnectionError, requests.Timeout)):
                    msg = "Нет связи с интернетом или сервис недоступен. Попробуйте позже."
                self.events.put(("state", row, "error", "ошибка", ERR))
                self.events.put(("error_text", row, f"Не удалось распознать:\n\n{msg}"))
                continue
            if not text.strip():
                self.events.put(("state", row, "error", "речь не найдена", ERR))
                continue
            output_path(row.path).write_text(text + "\n", encoding="utf-8")
            took = human_duration(time.time() - started)
            self.events.put(("state", row, "done", f"готово ✓  {took}", OK))
        self.events.put(("finished",))

    def poll(self):
        while not self.events.empty():
            ev = self.events.get()
            kind, row = ev[0], ev[1] if len(ev) > 1 else None
            if row is not None and isinstance(row, FileRow) and not row.winfo_exists():
                continue
            if kind == "duration":
                row.set_duration(ev[2])
                self.refresh_summary()
            elif kind == "state":
                row.set_state(ev[2], ev[3], ev[4])
                if self.selected is row or (ev[2] == "done" and self.selected is None):
                    self.select(row)
                self.refresh_summary()
            elif kind == "progress":
                row.set_progress(ev[2], ev[3])
                row.status.configure(text=f"распознаю… {round(100 * ev[2] / ev[3])}%")
            elif kind == "error_text":
                row.status.configure(text="ошибка")
                row.error = ev[2]
                if self.selected is row:
                    self.show_text(ev[2])
            elif kind == "quota":
                messagebox.showwarning(
                    "Транскрибатор", "Дневной лимит Gemini для кыргызского исчерпан, "
                                     "он обновится завтра. Остальные файлы не обработаны.")
            elif kind == "finished":
                self.busy = False
                self.mode.configure(state="normal")
                self.go.configure(text="Транскрибировать", fg_color=ACCENT,
                                  hover_color=("#1d4ed8", "#2563eb"))
                for r in self.rows:
                    if r.state_name == "waiting":
                        r.set_state("waiting", "ждёт")
                self.refresh_summary()
        self.root.after(150, self.poll)


def main():
    root = Window()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
