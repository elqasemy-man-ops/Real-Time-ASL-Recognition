from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path

import customtkinter as ctk
import numpy as np
import tkinter as tk

from app_controller import AppController
from gui_app import (
    COLORS,
    DARK_MESSAGE,
    AppGUI,
    display_letter,
    frame_is_dark,
    readable_error,
    text_font_size,
)
from speech import VoiceOption
from words import load_words, normalize


BASE_DIR = Path(__file__).resolve().parent


class FakeSpeech:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.rate = 200
        self.voice_id = ""
        self.voices: tuple = ()

    def speak(self, text: str) -> None:
        self.spoken.append(text)

    def set_rate(self, value: int) -> None:
        self.rate = int(value)

    def set_voice(self, voice_id: str) -> None:
        self.voice_id = voice_id

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


class FakeDetector:
    def close(self) -> None:
        pass


class FakeCamera:
    def open(self) -> None:
        pass

    def read(self) -> object:
        return object()

    def release(self) -> None:
        pass


class BrokenSpeech(FakeSpeech):
    def speak(self, text: str) -> None:
        raise RuntimeError("voix absente")


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class AppControllerTests(unittest.TestCase):
    def make_controller(
        self,
        speech: FakeSpeech | None = None,
        auto_speak: bool = False,
        language: str = "fr",
        clock: FakeClock | None = None,
    ) -> AppController:
        engine = speech or FakeSpeech()
        return AppController(
            predictor=object(),
            detector=FakeDetector(),
            speech=engine,
            auto_speak=auto_speak,
            language=language,
            clock=clock,
        )

    def test_letter_validation_requires_stable_duration(self) -> None:
        controller = self.make_controller()
        for step in range(7):
            controller.submit_letter("A", True, now=step * 0.1)
        self.assertEqual(controller.sentence, "")
        controller.submit_letter("A", True, now=0.8)
        self.assertEqual(controller.sentence, "A")

    def test_letter_held_0_8s_is_validated(self) -> None:
        controller = self.make_controller()
        for step in range(9):
            controller.submit_letter("B", True, now=step * 0.1)
        self.assertEqual(controller.sentence, "B")

    def test_changing_letter_every_0_2s_never_validates(self) -> None:
        controller = self.make_controller()
        for step in range(20):
            letter = "A" if step % 2 == 0 else "B"
            controller.submit_letter(letter, True, now=step * 0.2)
        self.assertEqual(controller.sentence, "")

    def test_same_letter_is_validated_once_until_pause(self) -> None:
        controller = self.make_controller()
        for step in range(31):
            controller.submit_letter("A", True, now=step * 0.1)
        self.assertEqual(controller.sentence, "A")
        controller.submit_letter("?", False, now=3.1)
        for step in range(9):
            controller.submit_letter("A", True, now=3.2 + step * 0.1)
        self.assertEqual(controller.sentence, "AA")

    def test_validation_speed_presets(self) -> None:
        controller = self.make_controller()
        controller.set_validation_speed("Rapide")
        self.assertEqual(controller._validator.stable_seconds, 0.4)
        controller.set_validation_speed("Prudent")
        self.assertEqual(controller._validator.stable_seconds, 1.2)

    def test_voice_initialization_is_deferred_without_injected_engine(self) -> None:
        controller = AppController(predictor=object(), detector=FakeDetector())
        self.assertFalse(controller.voice_ready)
        self.assertEqual(controller.available_voices, ())
        controller.shutdown()

    def test_auto_space_when_hand_is_down(self) -> None:
        controller = self.make_controller()
        controller.set_sentence("HELLO")
        controller.update_presence(True, now=0.0)
        controller.update_presence(False, now=1.0)
        self.assertEqual(controller.sentence, "HELLO")
        controller.update_presence(False, now=2.6)
        self.assertEqual(controller.sentence, "HELLO ")
        controller.update_presence(False, now=4.0)
        self.assertEqual(controller.sentence, "HELLO ")

    def test_backspace_and_clear(self) -> None:
        controller = self.make_controller()
        controller.set_sentence("ABC")
        controller.backspace()
        self.assertEqual(controller.sentence, "AB")
        controller.clear()
        self.assertEqual(controller.sentence, "")

    def test_suggestion_without_accents_finds_accented_word(self) -> None:
        controller = self.make_controller()
        controller.set_sentence("reun")
        self.assertIn("réunion", controller.suggestions)
        controller.apply_suggestion("réunion")
        self.assertEqual(controller.sentence, "réunion ")

    def test_suggestion_with_accents(self) -> None:
        controller = self.make_controller()
        controller.set_sentence("exper")
        self.assertIn("expérience", controller.suggestions)
        controller.set_sentence("etre")
        self.assertIn("être", controller.suggestions)

    def test_apply_suggestion_replaces_partial_word(self) -> None:
        controller = self.make_controller()
        controller.set_sentence("je suis dis")
        controller.apply_suggestion("disponible")
        self.assertEqual(controller.sentence, "je suis disponible ")

    def test_empty_prefix_suggests_french_starts(self) -> None:
        controller = self.make_controller()
        self.assertEqual(controller.suggestions, ("Bonjour", "Merci", "Je"))

    def test_b_suggestions_start_with_b(self) -> None:
        controller = self.make_controller()
        controller.set_sentence("B")
        self.assertTrue(controller.suggestions)
        for word in controller.suggestions:
            self.assertTrue(normalize(word).startswith("b"), word)

    def test_apply_suggestion_at_replaces_partial_word(self) -> None:
        controller = self.make_controller()
        controller.set_sentence("B")
        suggestion = controller.suggestions[0]
        controller.apply_suggestion_at(0)
        self.assertEqual(controller.sentence, suggestion + " ")
        self.assertNotIn("B", controller.sentence)

    def test_invalid_suggestion_index_has_no_effect(self) -> None:
        controller = self.make_controller()
        controller.set_sentence("B")
        for index in (-1, 3, 99, "x", None):
            controller.apply_suggestion_at(index)
            self.assertEqual(controller.sentence, "B")
        controller.suggestions = ("", "", "")
        controller.apply_suggestion_at(0)
        self.assertEqual(controller.sentence, "B")

    def test_suggestions_change_after_validated_letter(self) -> None:
        controller = self.make_controller()
        before = controller.suggestions
        for step in range(9):
            controller.submit_letter("B", True, now=step * 0.1)
        self.assertEqual(controller.sentence, "B")
        self.assertNotEqual(controller.suggestions, before)
        self.assertTrue(normalize(controller.suggestions[0]).startswith("b"))

    def test_words_fr_has_no_duplicates_ignoring_accents(self) -> None:
        words = load_words("fr")
        self.assertGreaterEqual(len(words), 1500)
        keys = [normalize(word) for word in words]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertNotIn("", keys)

    def test_empty_sentence_is_not_spoken(self) -> None:
        speech = FakeSpeech()
        controller = self.make_controller(speech)
        self.assertFalse(controller.speak(wait=True))
        self.assertEqual(controller.history, [])
        self.assertEqual(speech.spoken, [])

    def test_history_records_spoken_phrase(self) -> None:
        speech = FakeSpeech()
        controller = self.make_controller(speech)
        controller.set_sentence("HELLO")
        self.assertTrue(controller.speak(wait=True))
        self.assertEqual(len(controller.history), 1)
        self.assertEqual(controller.history[0].text, "HELLO")
        self.assertIsInstance(controller.history[0].time, datetime)
        self.assertEqual(speech.spoken, ["HELLO"])

    def test_quick_phrase_is_spoken_and_recorded(self) -> None:
        speech = FakeSpeech()
        controller = self.make_controller(speech)
        self.assertTrue(controller.speak_quick_phrase("Thank you", wait=True))
        self.assertEqual(controller.history[0].text, "Thank you")
        self.assertEqual(speech.spoken, ["Thank you"])

    def test_french_quick_phrases_are_loaded_from_file(self) -> None:
        controller = self.make_controller()
        self.assertEqual(len(controller.quick_phrases), 12)
        self.assertIn("Je ne peux pas parler, je vous écoute", controller.quick_phrases)
        self.assertIn("Pouvez-vous répéter, s'il vous plaît ?", controller.quick_phrases)

    def test_english_quick_phrases_are_kept(self) -> None:
        controller = self.make_controller(language="en")
        self.assertIn("Thank you", controller.quick_phrases)

    def test_french_voice_is_selected(self) -> None:
        speech = FakeSpeech()
        speech.voices = (
            VoiceOption("en-1", "Microsoft Zira Desktop", "en-US"),
            VoiceOption("fr-1", "Microsoft Hortense Desktop", "fr-FR"),
        )
        controller = self.make_controller(speech, language="fr")
        self.assertEqual(controller.voice_id, "fr-1")
        self.assertEqual(speech.voice_id, "fr-1")
        self.assertIn("française", controller.voice_notice)

    def test_english_voice_is_selected(self) -> None:
        speech = FakeSpeech()
        speech.voices = (
            VoiceOption("fr-1", "Microsoft Hortense Desktop", "fr-FR"),
            VoiceOption("en-1", "Microsoft Zira Desktop", "en-US"),
        )
        controller = self.make_controller(speech, language="en")
        self.assertEqual(controller.voice_id, "en-1")
        self.assertEqual(speech.voice_id, "en-1")

    def test_missing_french_voice_uses_default_with_notice(self) -> None:
        speech = FakeSpeech()
        speech.voices = (VoiceOption("en-1", "Microsoft Zira Desktop", "en-US"),)
        controller = self.make_controller(speech, language="fr")
        self.assertEqual(controller.voice_id, "en-1")
        self.assertIn("Aucune voix française trouvée", controller.voice_notice)

    def test_replay_last_keeps_history_size(self) -> None:
        speech = FakeSpeech()
        controller = self.make_controller(speech)
        controller.set_sentence("HI")
        controller.speak(wait=True)
        controller.replay_last(wait=True)
        self.assertEqual(len(controller.history), 1)
        self.assertEqual(speech.spoken, ["HI", "HI"])

    def test_auto_speak_after_three_seconds_without_hand(self) -> None:
        speech = FakeSpeech()
        controller = self.make_controller(speech, auto_speak=True)
        controller.set_sentence("HELLO")
        controller.update_presence(True, now=0.0)
        controller.update_presence(False, now=1.0)
        controller.update_presence(False, now=2.6)
        self.assertEqual(speech.spoken, [])
        controller.update_presence(False, now=4.2)
        controller.shutdown()
        self.assertEqual(speech.spoken, ["HELLO"])
        controller.update_presence(False, now=6.0)
        self.assertEqual(speech.spoken, ["HELLO"])

    def test_speech_failure_is_recorded_without_crash(self) -> None:
        controller = self.make_controller(BrokenSpeech())
        controller.set_sentence("HELLO")
        self.assertTrue(controller.speak(wait=True))
        self.assertIn("Lecture vocale impossible", controller.speech_error)
        self.assertEqual(len(controller.history), 1)

    def test_language_switch_updates_words_and_phrases(self) -> None:
        controller = self.make_controller()
        controller.set_language("en")
        self.assertIn("Thank you", controller.quick_phrases)
        controller.set_sentence("")
        self.assertIn("Hello", controller.suggestions)
        controller.set_language("fr")
        self.assertIn("Merci beaucoup", controller.quick_phrases)
        controller.set_sentence("")
        self.assertIn("Bonjour", controller.suggestions)

    def test_error_messages_are_single_line(self) -> None:
        message = readable_error("Webcam", RuntimeError("ligne 1\nTraceback (most recent call last):"))
        self.assertNotIn("\n", message)
        self.assertNotIn("Traceback", message)

    def test_no_interface_label_contains_unknown(self) -> None:
        root = ctk.CTk()
        root.withdraw()
        app = AppGUI(root, self.make_controller(), FakeCamera())
        root.update_idletasks()

        def walk(widget: object) -> None:
            try:
                text = str(widget.cget("text"))
            except Exception:
                text = ""
            self.assertNotIn("Unknown", text)
            for child in widget.winfo_children():
                walk(child)

        self.assertEqual(display_letter("Unknown"), "·")
        self.assertEqual(display_letter("A"), "A")
        walk(root)
        app.on_close()

    def test_hidden_gui_builds_twelve_quick_phrases_and_draws_frames(self) -> None:
        root = ctk.CTk()
        root.withdraw()
        app = AppGUI(root, self.make_controller(), FakeCamera())
        app.root.update_idletasks()
        self.assertEqual(len(app.quick_buttons), 12)
        self.assertTrue(all(button.cget("wraplength") >= 120 for button in app.quick_buttons))
        app._draw_frame(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertIsNotNone(app._photo)
        app._draw_frame(np.full((240, 320, 3), 255, dtype=np.uint8))
        app.on_close()

    def test_dark_frame_message(self) -> None:
        from types import SimpleNamespace

        self.assertTrue(frame_is_dark(np.zeros((240, 320, 3), dtype=np.uint8)))
        self.assertFalse(frame_is_dark(np.full((240, 320, 3), 255, dtype=np.uint8)))
        root = ctk.CTk()
        root.withdraw()
        app = AppGUI(root, self.make_controller(), FakeCamera())
        app.root.update_idletasks()
        state = SimpleNamespace(detected=False, letter="Unknown", confidence=None, progress=0.0)
        app._draw_frame(np.zeros((240, 320, 3), dtype=np.uint8))
        app._update_state(state)
        self.assertEqual(app.status_label.cget("text"), DARK_MESSAGE)
        app._draw_frame(np.full((240, 320, 3), 255, dtype=np.uint8))
        app._update_state(state)
        self.assertNotEqual(app.status_label.cget("text"), DARK_MESSAGE)
        app.on_close()

    def test_language_change_keeps_sentence(self) -> None:
        root = ctk.CTk()
        root.withdraw()
        app = AppGUI(root, self.make_controller(), FakeCamera())
        app.root.update_idletasks()
        app.controller.set_sentence("BONJOUR")
        app.toggle_language()
        self.assertEqual(app.controller.sentence, "BONJOUR")
        self.assertIn("la phrase déjà écrite n'est pas traduite", app.status_label.cget("text"))
        app.on_close()

    def test_settings_panel_toggles_three_times_with_voice_options(self) -> None:
        speech = FakeSpeech()
        speech.voices = (
            VoiceOption("fr-1", "Microsoft Hortense Desktop", "fr-FR"),
            VoiceOption("en-1", "Microsoft Zira Desktop", "en-US"),
        )
        controller = self.make_controller(speech)
        root = ctk.CTk()
        root.withdraw()
        app = AppGUI(root, controller, FakeCamera())
        root.update_idletasks()
        self.assertFalse(hasattr(app, "_settings_window"))
        for _ in range(3):
            app.toggle_settings()
            self.assertTrue(app._settings_visible)
            menu = app._settings_controls["voice_menu"]
            self.assertEqual(menu.get(), "Microsoft Hortense Desktop")
            app.toggle_settings()
            self.assertFalse(app._settings_visible)
            root.update_idletasks()
        app.on_close()

    def test_text_font_size_thresholds(self) -> None:
        expected = {10: 28, 50: 24, 90: 20, 150: 16, 300: 14}
        for length, size in expected.items():
            self.assertEqual(text_font_size("a" * length), size)

    def test_two_hundred_character_sentence_stays_synchronized(self) -> None:
        text = ("Bonjour le monde " * 12)[:200]
        self.assertEqual(len(text), 200)
        controller = self.make_controller()
        root = ctk.CTk()
        root.withdraw()
        app = AppGUI(root, controller, FakeCamera())
        root.update_idletasks()
        controller.set_sentence(text)
        app.refresh_text()
        self.assertEqual(app.sentence_box.get("1.0", "end-1c"), text)
        self.assertEqual(app.sentence_box.cget("font")[1], 14)
        app.sentence_box.delete("1.0", tk.END)
        app.sentence_box.insert("1.0", text)
        app._on_sentence_box_change()
        self.assertEqual(controller.sentence, text)
        app.on_close()

    def test_color_constants_have_no_green_or_orange(self) -> None:
        forbidden = {"22C55E", "F59E0B", "14B8A6", "16A34A", "052E16", "3B2500"}
        for color in COLORS.values():
            self.assertNotIn(color.upper().lstrip("#"), forbidden)
        self.assertEqual(COLORS["BG"], "#0A0A0A")
        self.assertEqual(COLORS["ACCENT"], "#2563EB")


if __name__ == "__main__":
    unittest.main(verbosity=2)
