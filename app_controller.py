from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from hand_detector import HandDetection, HandDetector
from predictor import UNKNOWN, Predictor, PredictorError
from speech import SpeechEngine
from stabilizer import LandmarkSmoother, TimedLetterValidator
from words import replace_partial, suggest_words


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_QUICK_PHRASES = {
    "fr": (
        "Bonjour",
        "Merci beaucoup",
        "Oui",
        "Non",
        "Pouvez-vous répéter, s'il vous plaît ?",
        "Je suis sourd(e), je communique avec la langue des signes",
        "Je ne peux pas parler, je vous écoute",
        "Enchanté de vous rencontrer",
        "Je suis très motivé(e) par ce poste",
        "Pouvez-vous écrire votre question ?",
        "Un instant, s'il vous plaît",
        "Au revoir, bonne journée",
    ),
    "en": (
        "Hello",
        "Thank you",
        "Yes",
        "No",
        "Please repeat",
        "I cannot speak",
        "Nice to meet you",
        "Goodbye",
    ),
}
QUICK_PHRASE_FILES = {
    "fr": BASE_DIR / "quick_phrases_fr.txt",
    "en": BASE_DIR / "quick_phrases.txt",
}
WORD_FILES = {
    "fr": BASE_DIR / "words_fr.txt",
    "en": BASE_DIR / "words.txt",
}
LANGUAGE_LABELS = {"fr": "française", "en": "anglaise"}
DEFAULT_MODEL = BASE_DIR / "model_v2.p"
SPACE_DELAY = 1.5
AUTO_SPEAK_DELAY = 3.0
COOLDOWN_SECONDS = 0.4
VALIDATION_SPEEDS = {"Rapide": 0.4, "Normal": 0.7, "Prudent": 1.2}


@dataclass(frozen=True)
class HistoryEntry:
    text: str
    time: datetime

    @property
    def label(self) -> str:
        return f"{self.time:%H:%M:%S}  {self.text}"


@dataclass(frozen=True)
class FrameState:
    detected: bool
    letter: str
    confidence: float | None
    margin: float | None
    progress: float
    cooldown: bool
    detection: HandDetection | None


class AppController:
    def __init__(
        self,
        predictor: Predictor | None = None,
        detector: HandDetector | None = None,
        speech: Any | None = None,
        model_path: str | Path | None = None,
        confidence: float = 0.3,
        margin: float = 0.0,
        stable_seconds: float = VALIDATION_SPEEDS["Normal"],
        cooldown_seconds: float = COOLDOWN_SECONDS,
        clock: Callable[[], float] | None = None,
        auto_speak: bool = False,
        hand_down_space: bool = True,
        language: str = "fr",
        quick_phrases_path: str | Path | None = None,
        words_path: str | Path | None = None,
    ) -> None:
        self.language = "fr" if str(language).lower() not in ("fr", "en") else str(language).lower()
        self.quick_phrases_path = Path(
            quick_phrases_path or QUICK_PHRASE_FILES[self.language]
        )
        self.words_path = Path(words_path or WORD_FILES[self.language])
        self.confidence_threshold = float(confidence)
        self.margin_threshold = float(margin)
        self.auto_speak = bool(auto_speak)
        self.hand_down_space = bool(hand_down_space)
        self.sentence = ""
        self.history: list[HistoryEntry] = []
        self.status_message = ""
        self.speech_error = ""
        self.voice_notice = ""
        self.selected_voice_id = ""
        self._voice_lock = threading.RLock()
        self.voice_ready = speech is not None
        self._voice_init_started = speech is not None

        self.predictor = predictor if predictor is not None else Predictor(model_path or DEFAULT_MODEL)
        self.detector = detector if detector is not None else HandDetector()
        self.speech = speech
        if speech is not None:
            self._select_voice()

        self.validation_speed = "Normal"
        self._validator = TimedLetterValidator(stable_seconds, cooldown_seconds, clock)
        self._smoother = LandmarkSmoother()
        self._audio_thread: threading.Thread | None = None
        self._no_hand_since: float | None = None
        self._space_added = False
        self._auto_spoken = False
        self.quick_phrases = self.load_quick_phrases(
            self.quick_phrases_path, DEFAULT_QUICK_PHRASES[self.language]
        )
        self.suggestions = self.suggest(self.sentence)

    def init_voice(self) -> bool:
        with self._voice_lock:
            if self._voice_init_started:
                return self.voice_ready
            self._voice_init_started = True
        try:
            engine = SpeechEngine()
            with self._voice_lock:
                self.speech = engine
                self._select_voice()
        except Exception as exc:
            with self._voice_lock:
                self.speech = None
                self.speech_error = f"Voix indisponible: {exc}"
                self.voice_notice = "Aucune voix disponible sur cet appareil."
        with self._voice_lock:
            self.voice_ready = True
        return self.speech is not None

    def set_validation_speed(self, speed: str) -> None:
        label = str(speed)
        if label not in VALIDATION_SPEEDS:
            return
        self.validation_speed = label
        self._validator.stable_seconds = VALIDATION_SPEEDS[label]
        self._validator.reset()

    @staticmethod
    def load_quick_phrases(
        path: str | Path, fallback: tuple[str, ...] = DEFAULT_QUICK_PHRASES["fr"]
    ) -> tuple[str, ...]:
        file = Path(path)
        if not file.is_file():
            return fallback
        try:
            lines = [
                line.strip() for line in file.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
        except OSError:
            return fallback
        return tuple(lines) or fallback

    def suggest(self, text: str) -> tuple[str, ...]:
        return suggest_words(text, language=self.language, words_path=self.words_path)

    def set_language(self, language: str) -> None:
        label = "fr" if str(language).lower() not in ("fr", "en") else str(language).lower()
        if label == self.language:
            return
        self.language = label
        self.words_path = Path(WORD_FILES[label])
        self.quick_phrases_path = Path(QUICK_PHRASE_FILES[label])
        self.quick_phrases = self.load_quick_phrases(
            self.quick_phrases_path, DEFAULT_QUICK_PHRASES[label]
        )
        self.suggestions = self.suggest(self.sentence)
        with self._voice_lock:
            if self.speech is not None:
                self._select_voice()

    def _select_voice(self) -> None:
        voices = list(getattr(self.speech, "voices", ()) or ())
        if not voices:
            self.voice_notice = "Aucune voix disponible sur cet appareil."
            return
        markers = ("fr", "french", "hortense") if self.language == "fr" else ("zira", "english", "en-us", "en_gb")
        chosen = None
        for voice in voices:
            label = " ".join(
                str(getattr(voice, field, "")) for field in ("name", "id", "language")
            ).casefold()
            if any(marker in label for marker in markers):
                chosen = voice
                break
        if chosen is None:
            chosen = voices[0]
            self.voice_notice = (
                f"Aucune voix {LANGUAGE_LABELS[self.language]} trouvée ; "
                f"voix par défaut utilisée : {chosen.name}."
            )
        else:
            self.voice_notice = (
                f"Voix {LANGUAGE_LABELS[self.language]} sélectionnée : {chosen.name}."
            )
        self.selected_voice_id = str(chosen.id)
        self.speech.set_voice(self.selected_voice_id)

    @property
    def available_voices(self) -> tuple[tuple[str, str], ...]:
        with self._voice_lock:
            if not self.voice_ready or self.speech is None:
                return ()
            return tuple((voice.id, voice.name) for voice in self.speech.voices)

    @property
    def rate(self) -> int:
        with self._voice_lock:
            if not self.voice_ready or self.speech is None:
                return 200
            return int(getattr(self.speech, "rate", 200))

    def set_rate(self, value: int) -> None:
        with self._voice_lock:
            if self.voice_ready and self.speech is not None:
                self.speech.set_rate(int(value))

    @property
    def voice_id(self) -> str:
        with self._voice_lock:
            return self.selected_voice_id

    def set_voice(self, voice_id: str) -> None:
        with self._voice_lock:
            self.selected_voice_id = str(voice_id)
            if self.voice_ready and self.speech is not None:
                self.speech.set_voice(self.selected_voice_id)

    def set_sentence(self, text: str) -> None:
        self.sentence = str(text)
        self.suggestions = self.suggest(self.sentence)

    def add_letter(self, letter: str) -> None:
        self.set_sentence(self.sentence + str(letter))

    def add_space(self) -> None:
        if self.sentence and not self.sentence.endswith(" "):
            self.set_sentence(self.sentence + " ")

    def backspace(self) -> None:
        self.set_sentence(self.sentence[:-1])

    def clear(self) -> None:
        self.set_sentence("")
        self._validator.reset()

    def apply_suggestion(self, word: str) -> None:
        if not str(word).strip():
            return
        self.set_sentence(replace_partial(self.sentence, str(word)))

    def apply_suggestion_at(self, index: int) -> None:
        try:
            position = int(index)
        except (TypeError, ValueError):
            return
        if position < 0 or position >= len(self.suggestions):
            return
        self.apply_suggestion(self.suggestions[position])

    def submit_letter(
        self, letter: str, confident: bool = True, now: float | None = None
    ) -> tuple[str, float, bool]:
        _, progress, validated, in_cooldown = self._validator.update(
            letter, bool(confident), now
        )
        if validated is not None:
            self.add_letter(validated)
        return letter, progress, in_cooldown

    def update_presence(self, detected: bool, now: float | None = None) -> None:
        moment = time.perf_counter() if now is None else float(now)
        if detected:
            self._no_hand_since = None
            self._space_added = False
            self._auto_spoken = False
            return
        if self._no_hand_since is None:
            self._no_hand_since = moment
            self._space_added = False
            self._auto_spoken = False
        elapsed = moment - self._no_hand_since
        if self.hand_down_space and elapsed >= SPACE_DELAY and not self._space_added:
            self.add_space()
            self._space_added = True
        if (
            self.auto_speak
            and elapsed >= AUTO_SPEAK_DELAY
            and not self._auto_spoken
            and bool(self.sentence.strip())
        ):
            self.speak()
            self._auto_spoken = True

    def process_frame(self, frame: np.ndarray, now: float | None = None) -> FrameState:
        detected = False
        detection: HandDetection | None = None
        letter = UNKNOWN
        confidence: float | None = None
        margin: float | None = None
        progress = 0.0
        in_cooldown = False
        moment = time.perf_counter() if now is None else float(now)

        try:
            if getattr(self.detector, "video_mode", False):
                detections = self.detector.detect(frame, timestamp_ms=int(moment * 1000))
            else:
                detections = self.detector.detect(frame)
        except Exception as exc:
            detections = []
            self.status_message = f"Détection impossible: {exc}"

        self.update_presence(bool(detections), moment)
        if detections:
            detected = True
            detection = detections[0]
            smoothed = self._smoother.apply(detection.landmarks)
            try:
                prediction = self.predictor.predict_details(
                    smoothed, frame.shape[1], frame.shape[0]
                )
            except PredictorError as exc:
                self.status_message = f"Prédiction ignorée: {exc}"
            else:
                confident = Predictor.is_confident(
                    prediction.confidence,
                    prediction.margin,
                    self.confidence_threshold,
                    self.margin_threshold,
                )
                candidate = prediction.letter if confident else UNKNOWN
                letter, progress, in_cooldown = self.submit_letter(candidate, confident, moment)
                confidence = prediction.confidence
                margin = prediction.margin
        else:
            self._smoother.reset()
            self._validator.update(UNKNOWN, False, moment)

        return FrameState(
            detected, letter, confidence, margin, progress, in_cooldown, detection
        )

    def speak(self, text: str | None = None, record: bool = True, wait: bool = False) -> bool:
        content = (self.sentence if text is None else str(text)).strip()
        if not content or not self.voice_ready:
            return False
        if record:
            self.history.append(HistoryEntry(content, datetime.now()))
        if self.speech is None or self._audio_thread is not None and self._audio_thread.is_alive():
            if self.speech is not None and self._audio_thread is not None:
                self.speech.stop()
                self._audio_thread.join(timeout=1.0)
        if self.speech is None:
            return True
        thread = threading.Thread(
            target=self._speak_worker, args=(content,), daemon=True
        )
        self._audio_thread = thread
        thread.start()
        if wait:
            thread.join()
        return True

    def _speak_worker(self, content: str) -> None:
        try:
            self.speech.speak(content)
        except Exception as exc:
            self.speech_error = f"Lecture vocale impossible: {exc}"

    def replay_last(self, wait: bool = False) -> bool:
        if not self.history:
            return False
        return self.speak(self.history[-1].text, record=False, wait=wait)

    def speak_quick_phrase(self, text: str, wait: bool = False) -> bool:
        return self.speak(text, record=True, wait=wait)

    def shutdown(self) -> None:
        if self._audio_thread is not None and self._audio_thread.is_alive():
            if self.speech is not None:
                self.speech.stop()
            self._audio_thread.join(timeout=2.0)
        if self.speech is not None:
            self.speech.close()
        self.detector.close()
