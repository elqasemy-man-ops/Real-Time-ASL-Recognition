from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from hand_detector import HandDetector, HandDetectorError
from predictor import FEATURE_COUNT, LETTERS, Predictor, PredictorError


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_KAGGLE_DIR = BASE_DIR / "kaggle_asl/asl_alphabet_train/asl_alphabet_train"
DEFAULT_LEGACY_FILE = BASE_DIR / "data.pickle"
OUTPUT_FILE = BASE_DIR / "data_v2.pickle"
KAGGLE_WIDTH = 200
KAGGLE_HEIGHT = 200
LEGACY_WIDTH = 640
LEGACY_HEIGHT = 480
PROGRESS_EVERY = 500


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset ASL v2 (42 features x,y)")
    parser.add_argument(
        "--kaggle-dir", type=Path, default=DEFAULT_KAGGLE_DIR, help="racine Kaggle ASL Alphabet"
    )
    parser.add_argument(
        "--kaggle-per-class", type=int, default=400, help="images maximum par lettre A-Z"
    )
    parser.add_argument("--legacy-data", type=Path, default=DEFAULT_LEGACY_FILE, help="ancien data.pickle")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE, help="fichier de sortie (non ecrase)")
    return parser.parse_args(argv)


def legacy_features(values: Any) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Ancien dataset incompatible: {data.shape}, attendu {FEATURE_COUNT} features.")
    if not np.isfinite(data).all():
        raise ValueError("Ancien dataset: valeurs non finies.")

    px = data[:, 0::2] * LEGACY_WIDTH
    py = data[:, 1::2] * LEGACY_HEIGHT
    width = np.max(px, axis=1)
    height = np.max(py, axis=1)
    box = np.maximum(width, height) * 1.2
    box = np.maximum(box, 1e-6)

    result = np.empty_like(data)
    result[:, 0::2] = (px - (width / 2.0)[:, None]) / box[:, None] + 0.5
    result[:, 1::2] = (py - (height / 2.0)[:, None]) / box[:, None] + 0.5
    return result


def load_legacy(path: Path) -> tuple[list[np.ndarray], list[str]]:
    if not path.is_file():
        print(f"Ancien dataset introuvable: {path}")
        return [], []
    try:
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        raw = np.asarray(payload["data"], dtype=np.float64)
        labels = np.asarray(payload["labels"])
    except Exception as exc:
        print(f"Lecture de {path} impossible: {exc}")
        return [], []

    if len(raw) != len(labels):
        print(f"Ancien dataset incoherent: {len(raw)} features pour {len(labels)} labels.")
        return [], []
    try:
        features = legacy_features(raw)
    except ValueError as exc:
        print(exc)
        return [], []

    kept: list[np.ndarray] = []
    kept_labels: list[str] = []
    seen: set[bytes] = set()
    duplicates = 0
    for row, label in zip(features, labels):
        key = np.ascontiguousarray(row).tobytes()
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        kept.append(row)
        kept_labels.append(str(label))
    print(f"Legacy: {len(raw)} lignes, {len(kept)} uniques, {duplicates} doublons supprimes.")
    return kept, kept_labels


def kaggle_samples(
    detector: HandDetector, root: Path, per_class: int
) -> tuple[list[np.ndarray], list[str], int]:
    data: list[np.ndarray] = []
    labels: list[str] = []
    missing = 0
    processed = 0

    for letter_index, letter in enumerate(LETTERS):
        class_dir = root / letter
        if not class_dir.is_dir():
            print(f"Dossier Kaggle absent: {class_dir}")
            continue
        images = sorted(
            path for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        for image_path in images[: max(0, per_class)]:
            processed += 1
            image = cv2.imread(str(image_path))
            if image is None:
                missing += 1
            else:
                detections = detector.detect(image)
                if detections:
                    try:
                        features = Predictor.extract_features(
                            detections[0].landmarks, KAGGLE_WIDTH, KAGGLE_HEIGHT
                        )
                    except PredictorError:
                        missing += 1
                    else:
                        data.append(features)
                        labels.append(str(letter_index))
                else:
                    missing += 1
            if processed % PROGRESS_EVERY == 0:
                print(f"Kaggle: {processed} images traitees, {missing} sans main.")
    return data, labels, missing


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.output.exists():
        print(f"Fichier deja existant, non ecrase: {args.output}")
        return 1
    if not args.kaggle_dir.is_dir():
        print(f"Dossier Kaggle introuvable: {args.kaggle_dir}")
        return 1

    legacy_data, legacy_labels = load_legacy(args.legacy_data)
    if not legacy_data:
        print("Aucun echantillon legacy exploitable.")
        return 1

    try:
        detector = HandDetector()
    except HandDetectorError as exc:
        print(f"Erreur MediaPipe: {exc}")
        return 1

    try:
        kaggle_data, kaggle_labels, missing = kaggle_samples(
            detector, args.kaggle_dir, args.kaggle_per_class
        )
    finally:
        detector.close()

    if not kaggle_data:
        print("Aucune main detectee dans les images Kaggle.")
        return 1

    data_array = np.asarray(legacy_data + kaggle_data, dtype=np.float64)
    label_array = np.asarray(legacy_labels + kaggle_labels)
    source_array = np.asarray(["legacy"] * len(legacy_data) + ["kaggle"] * len(kaggle_data))

    with args.output.open("wb") as stream:
        pickle.dump(
            {
                "data": data_array.tolist(),
                "labels": label_array.tolist(),
                "sources": source_array.tolist(),
            },
            stream,
        )

    print(f"Kaggle: {len(kaggle_data)} echantillons, {missing} images sans main detectee.")
    print(f"Legacy: {len(legacy_data)} echantillons uniques.")
    print(f"Total: {len(data_array)} echantillons, {FEATURE_COUNT} features.")
    print(f"Fichier ecrit: {args.output}. data.pickle et model.p intacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
