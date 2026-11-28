from __future__ import annotations

import argparse
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import customtkinter as ctk
import cv2
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

from app_controller import VALIDATION_SPEEDS, AppController
from camera import Camera, CameraError
from hand_detector import HandDetector, HandDetectorError
from predictor import Predictor, PredictorError


BASE_DIR = Path(__file__).resolve().parent
COLORS = {
    "BG": "#0A0A0A",
    "CARD": "#141414",
    "CARD_LIGHT": "#1F1F1F",
    "BORDER": "#2A2A2A",
    "ACCENT": "#2563EB",
    "ACCENT_HOVER": "#1D4ED8",
    "TEXT": "#FFFFFF",
    "MUTED": "#A3A3A3",
}
BG = COLORS["BG"]
CARD = COLORS["CARD"]
CARD_LIGHT = COLORS["CARD_LIGHT"]
BORDER = COLORS["BORDER"]
ACCENT = COLORS["ACCENT"]
ACCENT_HOVER = COLORS["ACCENT_HOVER"]
TEXT = COLORS["TEXT"]
MUTED = COLORS["MUTED"]
FONT = "Segoe UI"
MARGIN = 16
RADIUS = 16
DARK_THRESHOLD = 15.0
DARK_MESSAGE = "Image très sombre : allume la lumière ou vérifie la caméra."

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


@dataclass(frozen=True)
class FrameResult:
    frame: object | None = None
    state: object | None = None
    fps: float = 0.0
    error: str = ""


def display_letter(letter: object) -> str:
    text = str(letter).strip()
    if not text or text.casefold() == "unknown":
        return "·"
    return text


def suggestion_font_size(text: str) -> int:
    length = len(str(text).strip())
    if length <= 12:
        return 16
    if length <= 18:
        return 14
    return 12


def text_font_size(text: str) -> int:
    length = len(str(text))
    if length <= 30:
        return 28
    if length <= 60:
        return 24
    if length <= 100:
        return 20
    if length <= 160:
        return 16
    return 14


def frame_is_dark(frame: object) -> bool:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if getattr(frame, "ndim", 2) == 3 else frame
    return float(gray.mean()) < DARK_THRESHOLD


def readable_error(prefix: str, exc: Exception) -> str:
    detail = " ".join(str(exc).splitlines()).strip() or exc.__class__.__name__
    detail = detail.split("Traceback", 1)[0].strip() or exc.__class__.__name__
    return f"{prefix} : {detail[:180]}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Communication ASL avec voix")
    parser.add_argument("--model", type=Path, default=BASE_DIR / "model_v2.p")
    parser.add_argument("--confidence", type=float, default=0.3)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--benchmark", type=float, metavar="SECONDES",
        help="capture et détection pendant N secondes sans fenêtre, puis affiche les FPS moyens",
    )
    parser.add_argument(
        "--language", choices=("fr", "en"), default="fr", help="langue de l'interface et des mots"
    )
    return parser.parse_args(argv)


class AppGUI:
    def __init__(self, root: ctk.CTk, controller: AppController, camera: Camera) -> None:
        self.root = root
        self.controller = controller
        self.camera = camera
        self._after_id: str | None = None
        self._syncing_sentence = False
        self._photo: ImageTk.PhotoImage | None = None
        self._latest_frame: object | None = None
        self._big_window: ctk.CTkToplevel | None = None
        self._big_text_label: ctk.CTkLabel | None = None
        self._settings_visible = False
        self._settings_controls: dict[str, object] = {}
        self._history_count = 0
        self._history_expanded = True
        self._status_until = 0.0
        self._frame_queue: queue.Queue[FrameResult] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._voice_thread: threading.Thread | None = None
        self._fps = 0.0
        self._dark_frame = False
        self._voice_controls: list[object] = []
        self.quick_buttons: list[tk.Button] = []

        self.root.configure(fg_color=BG)
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        self.big_text_var = tk.StringVar()
        self.auto_speak_var = tk.BooleanVar(value=controller.auto_speak)
        self.hand_space_var = tk.BooleanVar(value=controller.hand_down_space)

        self._build_layout()
        self._bind_events()
        self.refresh_text()
        self.refresh_history()
        self.refresh_suggestions()
        if controller.voice_ready:
            self._voice_finished()
        else:
            self.status("Chargement de la voix...", hold=0.0)

    def _build_layout(self) -> None:
        top = ctk.CTkFrame(self.root, fg_color=CARD, corner_radius=RADIUS, height=64)
        top.grid(row=0, column=0, sticky="ew", padx=MARGIN, pady=(MARGIN, 8))
        top.grid_columnconfigure(0, weight=1)
        top.grid_columnconfigure(1, weight=2)
        top.grid_columnconfigure(2, weight=1)

        title = ctk.CTkLabel(
            top, text="Communication ASL", font=(FONT, 20, "bold"), text_color=TEXT,
            fg_color="transparent", anchor="w",
        )
        title.grid(row=0, column=0, sticky="w", padx=(MARGIN, 8))

        self.presence_label = ctk.CTkLabel(
            top, text="Aucune main", font=(FONT, 13, "bold"), text_color=TEXT,
            fg_color=BORDER, corner_radius=RADIUS, padx=18, pady=6,
        )
        self.presence_label.grid(row=0, column=1)

        top_right = ctk.CTkFrame(top, fg_color="transparent")
        top_right.grid(row=0, column=2, sticky="e", padx=(8, MARGIN))
        self.fps_label = ctk.CTkLabel(
            top_right, text="-- FPS", font=(FONT, 12), text_color=MUTED, fg_color="transparent"
        )
        self.fps_label.pack(side="left", padx=(0, 8))
        self.language_button = ctk.CTkButton(
            top_right, text=self.controller.language.upper(), width=56, height=34,
            corner_radius=RADIUS, font=(FONT, 12, "bold"), fg_color=CARD_LIGHT,
            hover_color=ACCENT_HOVER, text_color=TEXT, command=self.toggle_language,
        )
        self.language_button.pack(side="left", padx=(0, 8))
        self.settings_button = ctk.CTkButton(
            top_right, text="Réglages", width=96, height=34, corner_radius=RADIUS,
            font=(FONT, 12, "bold"), fg_color=CARD_LIGHT, hover_color=ACCENT_HOVER,
            text_color=TEXT, command=self.toggle_settings,
        )
        self.settings_button.pack(side="left")

        main = ctk.CTkFrame(self.root, fg_color="transparent")
        main.grid(row=1, column=0, sticky="nsew", padx=MARGIN, pady=(8, MARGIN))
        main.grid_columnconfigure(0, weight=3)
        main.grid_columnconfigure(1, weight=2)
        main.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(main, fg_color=CARD, corner_radius=RADIUS)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=0)
        left.grid_rowconfigure(2, weight=0)

        self.video_card = ctk.CTkFrame(left, fg_color=BG, corner_radius=RADIUS)
        self.video_card.grid(row=0, column=0, sticky="nsew", padx=MARGIN, pady=MARGIN)
        self.video_card.grid_columnconfigure(0, weight=1)
        self.video_card.grid_rowconfigure(0, weight=1)
        self.video_label = tk.Label(
            self.video_card, text="", bg=BG, bd=0, highlightthickness=0
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.video_label.bind("<Configure>", lambda _event: self._redraw_latest_frame())

        sign_card = ctk.CTkFrame(left, fg_color=CARD_LIGHT, corner_radius=RADIUS)
        sign_card.grid(row=1, column=0, sticky="ew", padx=MARGIN, pady=(4, 8))
        sign_card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            sign_card, text="Signe reconnu", font=(FONT, 12, "bold"),
            text_color=MUTED, fg_color="transparent", anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=MARGIN, pady=(10, 0))
        self.letter_label = ctk.CTkLabel(
            sign_card, text="·", font=(FONT, 64, "bold"), text_color=TEXT,
            fg_color="transparent", anchor="center",
        )
        self.letter_label.grid(row=1, column=0, sticky="ew", padx=MARGIN, pady=(2, 4))
        self.validation_bar = ctk.CTkProgressBar(
            sign_card, height=12, corner_radius=6, fg_color=BORDER, progress_color=ACCENT
        )
        self.validation_bar.set(0.0)
        self.validation_bar.grid(row=2, column=0, sticky="ew", padx=MARGIN)
        self.confidence_label = ctk.CTkLabel(
            sign_card, text="confiance 0 %", font=(FONT, 11),
            text_color=MUTED, fg_color="transparent", anchor="w",
        )
        self.confidence_label.grid(row=3, column=0, sticky="w", padx=MARGIN, pady=(4, MARGIN))

        self.status_label = ctk.CTkLabel(
            left, text="", font=(FONT, 12), text_color=MUTED, fg_color="transparent",
            anchor="w", wraplength=640, justify="left",
        )
        self.status_label.grid(row=2, column=0, sticky="w", padx=MARGIN, pady=(0, MARGIN))

        self.normal_panel = ctk.CTkScrollableFrame(main, fg_color=CARD, corner_radius=RADIUS)
        right = self.normal_panel
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        right.grid_columnconfigure(0, weight=1)

        phrase_card = ctk.CTkFrame(right, fg_color=CARD_LIGHT, corner_radius=RADIUS)
        phrase_card.grid(row=0, column=0, sticky="ew", pady=(MARGIN, 8))
        phrase_card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            phrase_card, text="Ma phrase", font=(FONT, 12, "bold"), text_color=MUTED,
            fg_color="transparent", anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=MARGIN, pady=(10, 2))
        self.sentence_box = ctk.CTkTextbox(
            phrase_card, height=150, corner_radius=RADIUS, wrap="word",
            fg_color=BG, text_color=TEXT, border_color=BORDER,
            font=(FONT, text_font_size(self.controller.sentence)), activate_scrollbars=True,
        )
        self.sentence_box.grid(
            row=1, column=0, sticky="ew", padx=MARGIN, pady=(0, MARGIN)
        )
        self.sentence_box.bind("<Return>", lambda _event: "break")
        self.sentence_box.bind("<KP_Enter>", lambda _event: "break")
        self.sentence_box.bind("<KeyRelease>", self._on_sentence_box_change)
        self.sentence_box.bind(
            "<<Paste>>",
            lambda _event: self.root.after_idle(self._on_sentence_box_change),
        )

        ctk.CTkLabel(
            right, text="Suggestions", font=(FONT, 12, "bold"), text_color=MUTED,
            fg_color="transparent", anchor="w",
        ).grid(row=1, column=0, sticky="w", pady=(8, 4))
        self.suggestion_frame = ctk.CTkFrame(right, fg_color="transparent")
        self.suggestion_frame.grid(row=2, column=0, sticky="ew")
        self.suggestion_frame.grid_columnconfigure((0, 1, 2), weight=1)
        self.suggestion_buttons = []
        self.suggestion_hints = []
        for index in range(3):
            cell = ctk.CTkFrame(self.suggestion_frame, fg_color="transparent")
            cell.grid(row=0, column=index, sticky="ew", padx=(0, 8) if index < 2 else 0)
            cell.grid_columnconfigure(0, weight=1)
            button = ctk.CTkButton(
                cell, text="", font=(FONT, 16, "bold"), height=48, corner_radius=18,
                fg_color=CARD_LIGHT, hover_color=ACCENT_HOVER, text_color=TEXT,
                command=lambda position=index: self.on_suggestion_index(position),
            )
            button.grid(row=0, column=0, sticky="ew")
            hint = ctk.CTkLabel(
                cell, text=f"F{index + 1}", font=(FONT, 10), text_color=MUTED,
                fg_color="transparent",
            )
            hint.grid(row=1, column=0, sticky="n")
            hint.bind(
                "<Button-1>",
                lambda _event, position=index: self.on_suggestion_index(position),
            )
            self.suggestion_buttons.append(button)
            self.suggestion_hints.append(hint)

        actions = ctk.CTkFrame(right, fg_color="transparent")
        actions.grid(row=3, column=0, sticky="ew", pady=(12, 8))
        actions.grid_columnconfigure((0, 1, 2), weight=1)
        for index, (label, command, width) in enumerate((
            ("Espace", self.on_space, 100),
            ("⌫ Lettre", self.on_backspace, 120),
            ("Tout effacer", self.on_clear, 140),
        )):
            ctk.CTkButton(
                actions, text=label, width=width, height=38, corner_radius=RADIUS,
                font=(FONT, 12), fg_color=CARD_LIGHT, hover_color=ACCENT_HOVER,
                text_color=TEXT, command=command,
            ).grid(row=0, column=index, sticky="ew", padx=(0, 8) if index < 2 else 0)

        self.speak_button = ctk.CTkButton(
            right, text="PARLER", height=64, corner_radius=RADIUS,
            font=(FONT, 22, "bold"), fg_color=ACCENT, hover_color=ACCENT_HOVER,
            text_color=TEXT, command=self.on_speak, state=tk.DISABLED,
        )
        self.speak_button.grid(row=4, column=0, sticky="ew", pady=(4, MARGIN))

        ctk.CTkLabel(
            right, text="Phrases rapides", font=(FONT, 12, "bold"), text_color=MUTED,
            fg_color="transparent", anchor="w",
        ).grid(row=5, column=0, sticky="w", pady=(8, 4))
        self.quick_frame = ctk.CTkFrame(right, fg_color="transparent")
        self.quick_frame.grid(row=6, column=0, sticky="ew")
        self.quick_frame.grid_columnconfigure(0, weight=1)
        self.quick_frame.bind("<Configure>", self._update_quick_wraplengths)
        self._build_quick_phrases()

        self.history_header = ctk.CTkButton(
            right, text="Historique  ▾", height=36, corner_radius=RADIUS,
            font=(FONT, 12, "bold"), fg_color=CARD_LIGHT, hover_color=ACCENT_HOVER,
            text_color=TEXT, command=self.toggle_history,
        )
        self.history_header.grid(row=7, column=0, sticky="ew", pady=(MARGIN, 4))
        self.history_content = ctk.CTkFrame(right, fg_color=CARD_LIGHT, corner_radius=RADIUS)
        self.history_content.grid(row=8, column=0, sticky="ew")
        self.history_box = ctk.CTkTextbox(
            self.history_content, height=120, corner_radius=RADIUS,
            fg_color=BG, text_color=TEXT, font=(FONT, 11), state="disabled",
        )
        self.history_box.pack(fill="both", expand=True, padx=8, pady=8)

        self.settings_panel = ctk.CTkScrollableFrame(
            main, fg_color=CARD, corner_radius=RADIUS
        )
        self.settings_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.settings_panel.grid_columnconfigure(0, weight=1)
        self.settings_panel.grid_remove()
        self._build_settings_panel()

    def _build_settings_panel(self) -> None:
        panel = self.settings_panel
        ctk.CTkButton(
            panel, text="← Retour", height=36, corner_radius=RADIUS,
            font=(FONT, 12, "bold"), fg_color=CARD_LIGHT, hover_color=ACCENT_HOVER,
            text_color=TEXT, command=self.toggle_settings,
        ).grid(row=0, column=0, sticky="ew", pady=(MARGIN, 8))

        ctk.CTkLabel(
            panel, text="Réglages", font=(FONT, 20, "bold"), text_color=TEXT,
            fg_color="transparent", anchor="w",
        ).grid(row=1, column=0, sticky="w")

        ctk.CTkLabel(
            panel, text="Vitesse de validation", font=(FONT, 12, "bold"),
            text_color=MUTED, fg_color="transparent", anchor="w",
        ).grid(row=2, column=0, sticky="w", pady=(MARGIN, 4))
        speed_button = ctk.CTkSegmentedButton(
            panel, values=list(VALIDATION_SPEEDS), variable=tk.StringVar(value=self.controller.validation_speed),
            command=self._on_validation_speed, height=36, corner_radius=RADIUS,
            fg_color=CARD_LIGHT, selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
            unselected_color=BORDER, unselected_hover_color=CARD_LIGHT,
            text_color=TEXT, font=(FONT, 12),
        )
        speed_button.grid(row=3, column=0, sticky="ew")
        ctk.CTkLabel(
            panel, text="0,4 s      0,7 s      1,2 s", font=(FONT, 10),
            text_color=MUTED, fg_color="transparent", anchor="w",
        ).grid(row=4, column=0, sticky="w", pady=(2, MARGIN))

        ctk.CTkLabel(
            panel, text="Voix", font=(FONT, 12, "bold"), text_color=MUTED,
            fg_color="transparent", anchor="w",
        ).grid(row=5, column=0, sticky="w", pady=(4, 4))
        voice_pairs = list(self.controller.available_voices)
        voice_ids = {name: voice_id for voice_id, name in voice_pairs}
        voice_names = list(voice_ids) or ["Aucune voix"]
        selected_id = self.controller.voice_id
        selected_name = next(
            (name for voice_id, name in voice_pairs if voice_id == selected_id),
            voice_names[0],
        )
        voice_menu = ctk.CTkOptionMenu(
            panel, values=voice_names, command=self._on_voice_selected,
            height=36, corner_radius=RADIUS, fg_color=CARD_LIGHT,
            button_color=ACCENT, button_hover_color=ACCENT_HOVER,
            text_color=TEXT, font=(FONT, 12),
        )
        voice_menu.set(selected_name)
        voice_menu.grid(row=6, column=0, sticky="ew")
        self._settings_controls["voice_menu"] = voice_menu
        self._settings_controls["voice_ids"] = voice_ids
        ctk.CTkButton(
            panel, text="Tester la voix", height=36, corner_radius=RADIUS,
            font=(FONT, 12), fg_color=CARD_LIGHT, hover_color=ACCENT_HOVER,
            text_color=TEXT, command=self._on_test_voice,
        ).grid(row=7, column=0, sticky="ew", pady=(6, MARGIN))

        ctk.CTkLabel(
            panel, text="Vitesse de la voix", font=(FONT, 12, "bold"),
            text_color=MUTED, fg_color="transparent", anchor="w",
        ).grid(row=8, column=0, sticky="w")
        self.rate_value_label = ctk.CTkLabel(
            panel, text=f"{self.controller.rate} diam/min", font=(FONT, 12),
            text_color=TEXT, fg_color="transparent", anchor="w",
        )
        self.rate_value_label.grid(row=9, column=0, sticky="w")
        rate_slider = ctk.CTkSlider(
            panel, from_=100, to=260, number_of_steps=16,
            command=self._on_rate_slider, height=20, progress_color=ACCENT,
            fg_color=BORDER, button_color=ACCENT, button_hover_color=ACCENT_HOVER,
        )
        rate_slider.set(self.controller.rate)
        rate_slider.grid(row=10, column=0, sticky="ew", pady=(4, MARGIN))

        ctk.CTkLabel(
            panel, text="Sensibilité (confiance)", font=(FONT, 12, "bold"),
            text_color=MUTED, fg_color="transparent", anchor="w",
        ).grid(row=11, column=0, sticky="w")
        self.confidence_value_label = ctk.CTkLabel(
            panel, text=f"{self.controller.confidence_threshold:.2f}", font=(FONT, 12),
            text_color=TEXT, fg_color="transparent", anchor="w",
        )
        self.confidence_value_label.grid(row=12, column=0, sticky="w")
        confidence_slider = ctk.CTkSlider(
            panel, from_=0.0, to=1.0, number_of_steps=20,
            command=self._on_confidence_slider, height=20, progress_color=ACCENT,
            fg_color=BORDER, button_color=ACCENT, button_hover_color=ACCENT_HOVER,
        )
        confidence_slider.set(self.controller.confidence_threshold)
        confidence_slider.grid(row=13, column=0, sticky="ew", pady=(4, MARGIN))

        ctk.CTkLabel(
            panel, text="Sensibilité (marge)", font=(FONT, 12, "bold"),
            text_color=MUTED, fg_color="transparent", anchor="w",
        ).grid(row=14, column=0, sticky="w")
        self.margin_value_label = ctk.CTkLabel(
            panel, text=f"{self.controller.margin_threshold:.2f}", font=(FONT, 12),
            text_color=TEXT, fg_color="transparent", anchor="w",
        )
        self.margin_value_label.grid(row=15, column=0, sticky="w")
        margin_slider = ctk.CTkSlider(
            panel, from_=0.0, to=0.5, number_of_steps=10,
            command=self._on_margin_slider, height=20, progress_color=ACCENT,
            fg_color=BORDER, button_color=ACCENT, button_hover_color=ACCENT_HOVER,
        )
        margin_slider.set(self.controller.margin_threshold)
        margin_slider.grid(row=16, column=0, sticky="ew", pady=(4, MARGIN))

        auto_speak = ctk.CTkSwitch(
            panel, text="Parole automatique", variable=self.auto_speak_var,
            command=self._on_auto_speak, fg_color=BORDER, progress_color=ACCENT,
            button_color=TEXT, button_hover_color=MUTED, text_color=TEXT,
            font=(FONT, 12),
        )
        auto_speak.grid(row=17, column=0, sticky="w", pady=(MARGIN, 6))
        hand_space = ctk.CTkSwitch(
            panel, text="Espace automatique", variable=self.hand_space_var,
            command=self._on_hand_space, fg_color=BORDER, progress_color=ACCENT,
            button_color=TEXT, button_hover_color=MUTED, text_color=TEXT,
            font=(FONT, 12),
        )
        hand_space.grid(row=18, column=0, sticky="w", pady=(0, MARGIN))

    def _build_quick_phrases(self) -> None:
        for button in self.quick_buttons:
            button.master.destroy()
        self.quick_buttons = []
        for index, phrase in enumerate(self.controller.quick_phrases):
            cell = ctk.CTkFrame(self.quick_frame, fg_color=CARD_LIGHT, corner_radius=16)
            cell.grid(row=index, column=0, sticky="ew", pady=3)
            cell.grid_columnconfigure(0, weight=1)
            button = tk.Button(
                cell, text=phrase, font=(FONT, 12), anchor="w", justify="left",
                wraplength=max(120, self.quick_frame.winfo_width() - 40),
                bg=CARD_LIGHT, fg=TEXT, activebackground=ACCENT_HOVER, activeforeground=TEXT,
                relief="flat", bd=0, highlightthickness=0, padx=12, pady=8, cursor="hand2",
                command=lambda value=phrase: self.on_quick_phrase(value),
            )
            button.grid(row=0, column=0, sticky="ew", padx=2, pady=2)
            self.quick_buttons.append(button)
        self._update_quick_wraplengths()
        self._voice_controls = [self.speak_button, *self.quick_buttons]
        if not self.controller.voice_ready:
            for button in self.quick_buttons:
                button.configure(state=tk.DISABLED)

    def _update_quick_wraplengths(self, *_event: object) -> None:
        wraplength = max(120, self.quick_frame.winfo_width() - 40)
        for button in self.quick_buttons:
            button.configure(wraplength=wraplength)

    def _bind_events(self) -> None:
        self.root.bind("<KeyPress-f>", self.on_key)
        self.root.bind("<KeyPress-F>", self.on_key)
        self.root.bind("<F1>", self.on_key)
        self.root.bind("<F2>", self.on_key)
        self.root.bind("<F3>", self.on_key)
        self.root.bind("<Escape>", self.on_key)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _on_sentence_box_change(self, *_event: object) -> None:
        if self._syncing_sentence:
            return
        raw = self.sentence_box.get("1.0", tk.END)
        text = raw.replace("\r", "").replace("\n", "")
        if text != raw[:-1] and text != raw:
            self._syncing_sentence = True
            self.sentence_box.delete("1.0", tk.END)
            self.sentence_box.insert("1.0", text)
            self.sentence_box.see(tk.END)
            self._syncing_sentence = False
        self.controller.set_sentence(text)
        self._update_text_fonts(text)
        self.refresh_suggestions()

    def _update_text_fonts(self, text: str) -> None:
        size = text_font_size(text)
        self.sentence_box.configure(font=(FONT, size))
        if self._big_text_label is not None:
            self._big_text_label.configure(font=(FONT, max(size, 28), "bold"))
        self.big_text_var.set(text or "...")

    def status(self, text: str, hold: float = 0.0) -> None:
        self._status_until = time.monotonic() + hold
        self.status_label.configure(text=text)

    def refresh_text(self) -> None:
        text = self.controller.sentence
        current = self.sentence_box.get("1.0", "end-1c")
        if current != text:
            self._syncing_sentence = True
            self.sentence_box.delete("1.0", tk.END)
            self.sentence_box.insert("1.0", text)
            self.sentence_box.see(tk.END)
            self._syncing_sentence = False
        self._update_text_fonts(text)

    def refresh_suggestions(self) -> None:
        suggestions = self.controller.suggestions
        for index, button in enumerate(self.suggestion_buttons):
            text = suggestions[index] if index < len(suggestions) else ""
            button.configure(
                text=text,
                font=(FONT, suggestion_font_size(text), "bold"),
                state=tk.NORMAL if text else tk.DISABLED,
            )
            self.suggestion_hints[index].configure(
                text_color=TEXT if text else MUTED
            )

    def refresh_history(self) -> None:
        if len(self.controller.history) == self._history_count:
            return
        self._history_count = len(self.controller.history)
        self.history_box.configure(state="normal")
        self.history_box.delete("1.0", tk.END)
        for entry in self.controller.history:
            self.history_box.insert(tk.END, entry.label + "\n")
        self.history_box.configure(state="disabled")
        self.history_box.yview(tk.END)

    def _redraw_latest_frame(self) -> None:
        if self._latest_frame is not None:
            self._draw_frame(self._latest_frame)

    def _draw_frame(self, frame: object) -> None:
        was_dark = self._dark_frame
        self._dark_frame = frame_is_dark(frame)
        if was_dark and not self._dark_frame:
            self._status_until = 0.0
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        available_width = max(1, self.video_label.winfo_width() - 8)
        available_height = max(1, self.video_label.winfo_height() - 8)
        if available_width > 8 and available_height > 8:
            scale = min(available_width / image.width, available_height / image.height)
            size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
            resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
            image = image.resize(size, resample)
        else:
            image.thumbnail((900, 600))
        self._photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self._photo)

    def _update_state(self, state: object, fps: float = 0.0) -> None:
        self.letter_label.configure(text=display_letter(state.letter))
        confidence = 0.0 if state.confidence is None else state.confidence
        self.confidence_label.configure(text=f"confiance {confidence * 100:.0f} %")
        self.validation_bar.set(max(0.0, min(1.0, state.progress)))
        self.presence_label.configure(
            text="Main détectée" if state.detected else "Aucune main",
            fg_color=ACCENT if state.detected else BORDER,
            text_color=TEXT,
        )
        self.fps_label.configure(text=f"{fps:.1f} FPS" if fps > 0 else "-- FPS")
        self.refresh_text()
        self.refresh_suggestions()
        self.refresh_history()
        if self._dark_frame:
            self.status_label.configure(text=DARK_MESSAGE)
        elif time.monotonic() >= self._status_until:
            notice = getattr(self.controller.detector, "video_notice", "")
            detail = " | ".join(
                part for part in (
                    self.controller.status_message,
                    notice,
                    self.controller.speech_error,
                    self.controller.voice_notice,
                ) if part
            )
            self.status_label.configure(text=detail or "Prêt.")

    @staticmethod
    def _publish_frame(destination: queue.Queue[FrameResult], result: FrameResult) -> None:
        try:
            destination.put_nowait(result)
            return
        except queue.Full:
            pass
        try:
            destination.get_nowait()
        except queue.Empty:
            pass
        try:
            destination.put_nowait(result)
        except queue.Full:
            pass

    def _voice_worker(self) -> None:
        self.controller.init_voice()
        try:
            self.root.after(0, self._voice_finished)
        except Exception:
            pass

    def _voice_finished(self) -> None:
        for control in self._voice_controls:
            control.configure(state=tk.NORMAL)
        self._refresh_voice_options()
        message = self.controller.speech_error or self.controller.voice_notice or "Voix prête."
        self.status(message, hold=6.0)

    def _refresh_voice_options(self) -> None:
        menu = self._settings_controls.get("voice_menu")
        if menu is None:
            return
        voices = list(self.controller.available_voices)
        voice_ids = {name: voice_id for voice_id, name in voices}
        names = list(voice_ids) or (
            ["Chargement..."] if not self.controller.voice_ready else ["Aucune voix"]
        )
        menu.configure(values=names, state=tk.NORMAL if voices else tk.DISABLED)
        selected = next(
            (name for voice_id, name in voices if voice_id == self.controller.voice_id),
            names[0],
        )
        menu.set(selected)
        self._settings_controls["voice_ids"] = voice_ids

    def _safe_setting(self, label: str, action: object, *args: object) -> None:
        try:
            action(*args)
        except Exception as exc:
            self.status(readable_error(label, exc), hold=4.0)

    def _on_validation_speed(self, value: str) -> None:
        self._safe_setting("Vitesse de validation", self.controller.set_validation_speed, value)

    def _on_voice_selected(self, name: str) -> None:
        voice_id = self._settings_controls.get("voice_ids", {}).get(name)
        if voice_id is None:
            self.status("Voix introuvable.", hold=4.0)
            return
        self._safe_setting("Voix", self.controller.set_voice, voice_id)

    def _on_test_voice(self) -> None:
        if not self.controller.voice_ready:
            self.status("Voix en cours de chargement...", hold=2.0)
            return
        self._safe_setting("Test voix", self.controller.speak, "Test", False)

    def _on_rate_slider(self, value: float) -> None:
        rate = int(float(value))
        self.rate_value_label.configure(text=f"{rate} diam/min")
        self._safe_setting("Vitesse de la voix", self.controller.set_rate, rate)

    def _on_confidence_slider(self, value: float) -> None:
        confidence = float(value)
        self.confidence_value_label.configure(text=f"{confidence:.2f}")
        self._safe_setting(
            "Sensibilité", setattr, self.controller, "confidence_threshold", confidence
        )

    def _on_margin_slider(self, value: float) -> None:
        margin = float(value)
        self.margin_value_label.configure(text=f"{margin:.2f}")
        self._safe_setting(
            "Sensibilité", setattr, self.controller, "margin_threshold", margin
        )

    def _on_auto_speak(self) -> None:
        self._safe_setting(
            "Parole automatique", setattr, self.controller, "auto_speak", self.auto_speak_var.get()
        )

    def _on_hand_space(self) -> None:
        self._safe_setting(
            "Espace automatique", setattr, self.controller, "hand_down_space", self.hand_space_var.get()
        )

    def _capture_worker(self) -> None:
        try:
            self.camera.open()
        except CameraError as exc:
            self._publish_frame(
                self._frame_queue, FrameResult(error=readable_error("Webcam", exc))
            )
            return
        started = time.perf_counter()
        frames = 0
        try:
            while not self._stop_event.is_set():
                moment = time.perf_counter()
                try:
                    frame = self.camera.read()
                except CameraError as exc:
                    self._publish_frame(
                        self._frame_queue, FrameResult(error=readable_error("Webcam", exc))
                    )
                    return
                state = self.controller.process_frame(frame, now=moment)
                if state.detection is not None:
                    try:
                        self.controller.detector.draw(frame, state.detection)
                    except Exception:
                        pass
                frames += 1
                elapsed = time.perf_counter() - started
                fps = frames / elapsed if elapsed > 0 else 0.0
                self._publish_frame(self._frame_queue, FrameResult(frame, state, fps))
        finally:
            self.camera.release()

    def _poll_frames(self) -> None:
        latest: FrameResult | None = None
        while True:
            try:
                latest = self._frame_queue.get_nowait()
            except queue.Empty:
                break
        if latest is not None:
            if latest.error:
                self.status(latest.error)
            elif latest.frame is not None and latest.state is not None:
                self._latest_frame = latest.frame
                self._draw_frame(latest.frame)
                self._update_state(latest.state, latest.fps)
        self._after_id = self.root.after(30, self._poll_frames)

    def _focus_sentence(self) -> None:
        self.sentence_box.focus_set()
        self.sentence_box.see(tk.END)

    def on_space(self) -> None:
        self.controller.add_space()
        self.refresh_text()
        self.refresh_suggestions()
        self._focus_sentence()

    def on_backspace(self) -> None:
        self.controller.backspace()
        self.refresh_text()
        self.refresh_suggestions()
        self._focus_sentence()

    def on_clear(self) -> None:
        self.controller.clear()
        self.refresh_text()
        self.refresh_suggestions()
        self._focus_sentence()

    def on_suggestion_index(self, index: int) -> None:
        self.controller.apply_suggestion_at(index)
        self.refresh_text()
        self.refresh_suggestions()
        self._focus_sentence()

    def on_speak(self) -> None:
        if not self.controller.voice_ready:
            self.status("Voix en cours de chargement...", hold=2.0)
            return
        if not self.controller.speak():
            self.status("Rien à prononcer : la phrase est vide.", hold=2.0)
        elif self.controller.speech_error:
            self.status("Phrase notée, voix indisponible.", hold=2.0)
        else:
            self.status("Phrase prononcée.", hold=2.0)
        self.refresh_history()

    def on_replay(self) -> None:
        self.status(
            "Dernière phrase relue." if self.controller.replay_last()
            else "Aucune phrase dans l'historique."
        )
        self.refresh_history()

    def on_quick_phrase(self, phrase: str) -> None:
        if not self.controller.voice_ready:
            self.status("Voix en cours de chargement...", hold=2.0)
            return
        self.controller.speak_quick_phrase(phrase)
        self.status(f"Phrase rapide : {phrase}", hold=2.0)
        self.refresh_history()

    def toggle_language(self) -> None:
        target = "en" if self.controller.language == "fr" else "fr"
        self.controller.set_language(target)
        self.language_button.configure(text=target.upper())
        self._build_quick_phrases()
        self.refresh_text()
        self.refresh_suggestions()
        self._refresh_voice_options()
        self.status(
            f"Langue : {target.upper()} (la phrase déjà écrite n'est pas traduite)", hold=4.0
        )

    def toggle_history(self) -> None:
        self._history_expanded = not self._history_expanded
        self.history_header.configure(text="Historique  ▾" if self._history_expanded else "Historique  ▸")
        if self._history_expanded:
            self.history_content.grid(row=8, column=0, sticky="ew")
        else:
            self.history_content.grid_forget()

    def toggle_settings(self) -> None:
        try:
            if self._settings_visible:
                self.settings_panel.grid_remove()
                self.normal_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
                self._settings_visible = False
                self.status("Réglages fermés.", hold=2.0)
            else:
                self.normal_panel.grid_remove()
                self.settings_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
                self._settings_visible = True
                self._refresh_voice_options()
                self.status("Réglages ouverts.", hold=2.0)
        except Exception as exc:
            self.status(readable_error("Réglages", exc), hold=4.0)

    def on_key(self, event: tk.Event) -> None:
        suggestion = {"F1": 0, "F2": 1, "F3": 2}.get(event.keysym)
        if suggestion is not None:
            self.on_suggestion_index(suggestion)
            return
        if event.keysym == "Escape" and self._big_window is not None:
            self._big_window.destroy()
            self._big_window = None
            return
        if event.keysym in ("f", "F") and not isinstance(event.widget, (tk.Entry, tk.Text)):
            self.toggle_big_text()

    def toggle_big_text(self) -> None:
        if self._big_window is not None:
            self._big_window.destroy()
            self._big_window = None
            return
        window = ctk.CTkToplevel(self.root, fg_color=BG)
        window.attributes("-fullscreen", True)
        window.bind("<Escape>", self.on_key)
        window.bind("<F1>", self.on_key)
        window.bind("<F2>", self.on_key)
        window.bind("<F3>", self.on_key)
        label = ctk.CTkLabel(
            window, textvariable=self.big_text_var,
            font=(FONT, max(text_font_size(self.controller.sentence), 28), "bold"),
            text_color=TEXT, fg_color="transparent", wraplength=self.root.winfo_screenwidth() - 80,
            justify="center",
        )
        label.pack(fill="both", expand=True, padx=40, pady=40)
        window.bind("<Button-1>", lambda _event: self.toggle_big_text())
        self._big_window = window
        self._big_text_label = label

    def on_close(self) -> None:
        self._stop_event.set()
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
        if self._big_window is not None:
            self._big_window.destroy()
            self._big_window = None
        self._big_text_label = None
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=5.0)
        if self._voice_thread is not None and self._voice_thread.is_alive():
            self._voice_thread.join(timeout=5.0)
        self.controller.shutdown()
        self.camera.release()
        self.root.destroy()

    def start(self) -> None:
        if self.controller.voice_ready:
            self._voice_finished()
        else:
            self._voice_thread = threading.Thread(target=self._voice_worker, daemon=True)
            self._voice_thread.start()
        self._capture_thread = threading.Thread(target=self._capture_worker, daemon=True)
        self._capture_thread.start()
        self._poll_frames()


def run_benchmark(detector: HandDetector, camera: Camera, seconds: float) -> float:
    duration = float(seconds)
    if duration <= 0:
        raise ValueError("La durée du benchmark doit être positive.")
    camera.open()
    started = time.perf_counter()
    frames = 0
    try:
        while True:
            elapsed = time.perf_counter() - started
            if elapsed >= duration:
                break
            frame = camera.read()
            if getattr(detector, "video_mode", False):
                detector.detect(frame, timestamp_ms=int(elapsed * 1000))
            else:
                detector.detect(frame)
            frames += 1
    finally:
        camera.release()
    total = time.perf_counter() - started
    return frames / total if total > 0 else 0.0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.benchmark is not None:
        detector: HandDetector | None = None
        try:
            detector = HandDetector(video=True)
            camera = Camera(index=args.camera)
            fps = run_benchmark(detector, camera, args.benchmark)
            print(f"FPS moyens (capture + détection): {fps:.2f} sur {args.benchmark:g} s")
            if detector.video_notice:
                print(detector.video_notice)
            return 0
        except Exception as exc:
            print(f"Benchmark impossible: {readable_error('Erreur', exc)}")
            return 1
        finally:
            if detector is not None:
                detector.close()

    try:
        predictor = Predictor(args.model)
    except PredictorError as exc:
        root = ctk.CTk()
        root.withdraw()
        messagebox.showerror("Modèle introuvable", readable_error("Modèle", exc))
        root.destroy()
        return 1

    try:
        detector = HandDetector(video=True)
    except HandDetectorError as exc:
        root = ctk.CTk()
        root.withdraw()
        messagebox.showerror("Détection des mains indisponible", readable_error("Détection", exc))
        root.destroy()
        return 1

    try:
        controller = AppController(
            predictor=predictor, detector=detector, confidence=args.confidence,
            margin=args.margin, language=args.language,
        )
        camera = Camera(index=args.camera)
    except Exception as exc:
        detector.close()
        root = ctk.CTk()
        root.withdraw()
        messagebox.showerror("Webcam indisponible", readable_error("Webcam", exc))
        root.destroy()
        return 1

    root = ctk.CTk(fg_color=BG)
    root.title("Communication ASL")
    root.geometry("1280x800")
    app = AppGUI(root, controller, camera)
    app.start()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
