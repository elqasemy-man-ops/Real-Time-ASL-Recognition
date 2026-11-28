from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from augmentation import augment_features
from predictor import FEATURE_COUNT, LETTERS, Predictor


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data_v2.pickle"
MODEL_FILE = BASE_DIR / "model_v2.p"
BLOCK_SIZE = 20
TEST_BLOCK_STRIDE = 5


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrainement ASL v2 (42 features x,y)")
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="dataset v2")
    parser.add_argument("--output", type=Path, default=MODEL_FILE, help="modele de sortie")
    parser.add_argument(
        "--augmentations", type=int, default=2, help="variantes augmentees par echantillon de train"
    )
    parser.add_argument("--noise", type=float, default=0.003, help="sigma du bruit gaussien")
    parser.add_argument("--seed", type=int, default=42, help="graine aleatoire")
    return parser.parse_args(argv)


def legacy_test_indices(sources: np.ndarray, block_size: int = BLOCK_SIZE) -> np.ndarray:
    legacy_positions = np.flatnonzero(sources == "legacy")
    if len(legacy_positions) == 0:
        return np.empty(0, dtype=int)
    block_count = (len(legacy_positions) + block_size - 1) // block_size
    test_blocks = np.arange(0, block_count, TEST_BLOCK_STRIDE)
    if len(test_blocks) == 0:
        test_blocks = np.array([0])
    indices: list[int] = []
    for block in test_blocks:
        start = int(block) * block_size
        indices.extend(legacy_positions[start:start + block_size].tolist())
    return np.asarray(indices, dtype=int)


def augment_train(
    data: np.ndarray, labels: np.ndarray, count: int, rng: np.random.Generator, noise: float
) -> tuple[np.ndarray, np.ndarray]:
    if count <= 0:
        return data.copy(), labels.copy()
    rows = [data]
    targets = [labels]
    for variant in range(count):
        mirrored = True if variant % 2 == 0 else None
        augmented = np.asarray(
            [
                augment_features(row, rng=rng, mirror=mirrored, noise_std=noise)
                for row in data
            ],
            dtype=np.float64,
        )
        rows.append(augmented)
        targets.append(labels)
    return np.concatenate(rows, axis=0), np.concatenate(targets, axis=0)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.output.exists():
        print(f"Modele deja existant, non ecrase: {args.output}")
        return 1
    if not args.data.is_file():
        print(f"Dataset introuvable: {args.data}. Lancez d'abord create_dataset.py.")
        return 1

    with args.data.open("rb") as stream:
        payload = pickle.load(stream)

    data = np.asarray(payload["data"], dtype=np.float64)
    labels = np.asarray(payload["labels"])
    sources = np.asarray(payload.get("sources", ["legacy"] * len(data)))

    if data.ndim != 2 or data.shape[1] != FEATURE_COUNT:
        print(f"Dataset incompatible: {data.shape}, attendu {FEATURE_COUNT} features.")
        return 1
    if len({len(data), len(labels), len(sources)}) != 1:
        print("data_v2.pickle incoherent: tailles differentes.")
        return 1

    test_indices = legacy_test_indices(sources)
    if len(test_indices) == 0:
        print("Aucun echantillon legacy pour constituer le test.")
        return 1
    test_mask = np.zeros(len(data), dtype=bool)
    test_mask[test_indices] = True
    train_mask = ~test_mask

    train_data, train_labels = augment_train(
        data[train_mask], labels[train_mask], max(0, args.augmentations),
        np.random.default_rng(args.seed), args.noise,
    )
    test_data, test_labels = data[test_mask], labels[test_mask]

    if len(train_data) == 0 or len(test_data) == 0:
        print("Split vide: verifiez le dataset.")
        return 1

    legacy_total = int(np.count_nonzero(sources == "legacy"))
    print(
        f"Split: {len(test_indices)} legacy uniques en test "
        f"({len(test_indices) / legacy_total * 100:.1f}% du legacy), "
        f"blocs contigus de {BLOCK_SIZE} frames, un bloc sur {TEST_BLOCK_STRIDE}."
    )
    print(f"Train: {len(train_data)} echantillons (augmentations appliquees au train uniquement).")
    print(f"Test:  {len(test_data)} echantillons (aucune augmentation).")

    model = RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1
    )
    model.fit(train_data, train_labels)

    predicted = model.predict(test_data)
    true_letters = np.array([Predictor.to_letter(value) for value in test_labels])
    predicted_letters = np.array([Predictor.to_letter(value) for value in predicted])
    accuracy = accuracy_score(true_letters, predicted_letters)

    print(f"\nAccuracy: {accuracy * 100:.3f}%")
    print(classification_report(
        true_letters, predicted_letters, labels=list(LETTERS), digits=4, zero_division=0
    ))

    matrix = confusion_matrix(true_letters, predicted_letters, labels=list(LETTERS))
    pairs: list[tuple[int, str, str]] = []
    for true_index in range(len(LETTERS)):
        for pred_index in range(len(LETTERS)):
            count = int(matrix[true_index, pred_index])
            if true_index != pred_index and count > 0:
                pairs.append((count, LETTERS[true_index], LETTERS[pred_index]))
    pairs.sort(reverse=True)

    print("10 paires les plus confondues (vrai -> predit : nombre):")
    if pairs:
        for count, true_letter, pred_letter in pairs[:10]:
            print(f"  {true_letter} -> {pred_letter} : {count}")
    else:
        print("  aucune confusion")

    with args.output.open("wb") as stream:
        pickle.dump({"model": model}, stream)

    print(f"\nModele enregistre dans {args.output}. model.p n'a pas ete modifie.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
