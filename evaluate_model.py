from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from predictor import LETTERS, Predictor, PredictorError


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data_v2.pickle"


def load_artifacts(model_path: Path | None, data_path: Path) -> tuple[Predictor, np.ndarray, np.ndarray]:
    predictor = Predictor(model_path) if model_path is not None else Predictor()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset introuvable: {data_path}")
    with data_path.open("rb") as stream:
        payload = pickle.load(stream)

    data = np.asarray(payload["data"], dtype=np.float64)
    labels = np.asarray(payload["labels"])
    if data.ndim != 2 or data.shape[1] != predictor.feature_count:
        raise ValueError(
            f"Dataset incompatible: {data.shape}, attendu {predictor.feature_count} features."
        )
    return predictor, data, labels


def print_matrix(matrix: np.ndarray, title: str) -> None:
    print(title)
    print("true\\pred " + " ".join(f"{letter:>3}" for letter in LETTERS))
    for letter, row in zip(LETTERS, matrix):
        print(f"{letter:>9} " + " ".join(f"{int(value):3d}" for value in row))


def evaluate(predictor: Predictor, data: np.ndarray, labels: np.ndarray, indices: np.ndarray | None):
    if indices is not None:
        data = data[indices]
        labels = labels[indices]

    true_letters = np.array([predictor.to_letter(value) for value in labels])
    predicted_letters = np.array(
        [predictor.to_letter(value) for value in predictor.model.predict(data)]
    )
    matrix = confusion_matrix(true_letters, predicted_letters, labels=list(LETTERS))
    print_matrix(matrix, "Matrice de confusion")
    print(f"Accuracy: {accuracy_score(true_letters, predicted_letters) * 100:.3f}%")
    print(classification_report(true_letters, predicted_letters, labels=list(LETTERS), digits=4))
    return true_letters, predicted_letters


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluation du modele v2, sans entrainement")
    parser.add_argument("--holdout", action="store_true", help="split aleatoire fixe (seed 42)")
    parser.add_argument("--model", type=Path, default=None, help="chemin explicite du modele")
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="dataset v2")
    args = parser.parse_args(argv)

    try:
        predictor, data, labels = load_artifacts(args.model, args.data)
    except (PredictorError, OSError, KeyError, ValueError) as exc:
        print(f"Chargement impossible: {exc}")
        return 1

    source_letters = {predictor.to_letter(value) for value in labels}
    print(f"Modele evalue: {predictor.path.name}")
    print(f"Echantillons: {len(data)} | classes data: {len(source_letters)} | classes modele: 26")
    print(
        "Correspondance labels data / classes modele:",
        source_letters == set(predictor.class_letters),
    )

    evaluate(predictor, data, labels, None)

    if args.holdout:
        indices = np.arange(len(data))
        _, test_indices = train_test_split(
            indices, test_size=0.2, shuffle=True, random_state=42, stratify=labels
        )
        print("\n--- Holdout aleatoire 20% (aucun entrainement) ---")
        evaluate(predictor, data, labels, test_indices)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
