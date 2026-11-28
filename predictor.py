from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


MODEL_FILE = "model_v2.p"
FEATURE_COUNT = 42
LETTERS = tuple(chr(ord("A") + index) for index in range(26))
UNKNOWN = "Unknown"


class PredictorError(RuntimeError):
    pass


@dataclass(frozen=True)
class Prediction:
    letter: str
    confidence: float | None
    margin: float | None
    raw_label: str
    top_letters: tuple[str, ...]


class Predictor:
    LANDMARK_COUNT = 21
    COORD_COUNT = 3
    FEATURE_COUNT = FEATURE_COUNT

    def __init__(self, model_path: str | Path | None = None):
        if model_path is not None:
            path = Path(model_path)
        else:
            path = Path(__file__).resolve().with_name(MODEL_FILE)
        if not path.is_file():
            raise PredictorError(
                f"Modele introuvable: {path}. Entrainement manuel requis: python train_classifier.py"
            )

        try:
            with path.open("rb") as stream:
                payload = pickle.load(stream)
        except Exception as exc:
            raise PredictorError(f"Chargement du modele impossible: {exc}") from exc

        model: Any = payload.get("model") if isinstance(payload, dict) else payload
        if model is None or not hasattr(model, "predict"):
            raise PredictorError("model_v2.p ne contient pas un classifieur utilisable.")

        expected = getattr(model, "n_features_in_", None)
        if expected is None or int(expected) != self.FEATURE_COUNT:
            raise PredictorError(
                f"Incompatibilite de dimensions: modele={expected}, attendu={self.FEATURE_COUNT}."
            )

        classes = getattr(model, "classes_", None)
        if classes is None or len(classes) == 0:
            raise PredictorError("Le modele ne declare aucune classe.")

        class_labels = tuple(str(item) for item in classes)
        class_letters = tuple(self.to_letter(item) for item in class_labels)
        if len(set(class_letters)) != 26 or set(class_letters) != set(LETTERS):
            raise PredictorError(f"Labels du modele incoherents avec A-Z: {class_labels}.")

        if not hasattr(model, "predict_proba"):
            raise PredictorError("Le modele ne fournit pas predict_proba.")

        self.model = model
        self.path = path
        self.feature_count = int(expected)
        self.class_labels = class_labels
        self.class_letters = class_letters

    @classmethod
    def extract_features(cls, landmarks: Any, width: float, height: float) -> np.ndarray:
        points = np.asarray(landmarks, dtype=np.float64)
        if points.shape != (cls.LANDMARK_COUNT, cls.COORD_COUNT):
            raise PredictorError(
                f"Landmarks invalides: {points.shape}, attendu="
                f"{(cls.LANDMARK_COUNT, cls.COORD_COUNT)}."
            )
        if not np.isfinite(points).all():
            raise PredictorError("Landmarks invalides: valeurs non finies.")
        width = float(width)
        height = float(height)
        if not np.isfinite(width) or not np.isfinite(height) or width <= 0 or height <= 0:
            raise PredictorError(f"Dimensions de frame invalides: {width}x{height}.")

        px = points[:, 0] * width
        py = points[:, 1] * height

        cx = (float(px.min()) + float(px.max())) / 2.0
        cy = (float(py.min()) + float(py.max())) / 2.0
        box = max(float(px.max()) - float(px.min()), float(py.max()) - float(py.min())) * 1.2
        box = max(box, 1e-6)

        norm_x = (px - cx) / box + 0.5
        norm_y = (py - cy) / box + 0.5

        features = np.empty(cls.FEATURE_COUNT, dtype=np.float64)
        features[0::2] = norm_x
        features[1::2] = norm_y
        return features

    @staticmethod
    def to_letter(value: Any) -> str:
        text = str(value).strip()
        if len(text) == 1 and text.isalpha():
            return text.upper()
        try:
            index = int(text)
        except (TypeError, ValueError) as exc:
            raise PredictorError(f"Classe inattendue dans le modele: {value!r}") from exc
        if not 0 <= index < len(LETTERS):
            raise PredictorError(f"Classe hors de la plage A-Z: {value!r}")
        return LETTERS[index]

    @staticmethod
    def is_confident(
        confidence: float | None,
        margin: float | None,
        confidence_threshold: float,
        margin_threshold: float,
    ) -> bool:
        if confidence is None:
            return False
        if confidence < confidence_threshold:
            return False
        if margin is not None and margin < margin_threshold:
            return False
        return True

    def predict_details(self, landmarks: Any, width: float, height: float) -> Prediction:
        features = self.extract_features(landmarks, width, height).reshape(1, -1)
        try:
            value = self.model.predict(features)[0]
            probabilities = np.asarray(self.model.predict_proba(features)[0], dtype=np.float64)
        except Exception as exc:
            raise PredictorError(f"Prediction impossible: {exc}") from exc

        letter = self.to_letter(value)
        order = np.argsort(probabilities)[::-1]
        confidence = float(probabilities[order[0]])
        margin = float(probabilities[order[0]] - probabilities[order[1]])
        top_letters = tuple(self.class_letters[int(index)] for index in order[:3])
        return Prediction(letter, confidence, margin, str(value), top_letters)

    def predict(self, landmarks: Any, width: float, height: float) -> tuple[str, float | None]:
        prediction = self.predict_details(landmarks, width, height)
        return prediction.letter, prediction.confidence
