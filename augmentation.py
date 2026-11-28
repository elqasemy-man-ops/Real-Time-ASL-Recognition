from __future__ import annotations

from typing import Any

import numpy as np

from predictor import FEATURE_COUNT, Predictor


LANDMARK_COUNT = 21
COORD_COUNT = 3


def features_to_landmarks(features: Any) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if values.shape != (FEATURE_COUNT,):
        raise ValueError(f"Features invalides: {values.shape}, attendu {(FEATURE_COUNT,)}")
    points = np.zeros((LANDMARK_COUNT, COORD_COUNT), dtype=np.float64)
    points[:, 0] = values[0::2]
    points[:, 1] = values[1::2]
    return points


def augment_landmarks(
    points: Any,
    width: float = 1.0,
    height: float = 1.0,
    rng: np.random.Generator | None = None,
    mirror: bool | None = None,
    rotation_degrees: float = 15.0,
    scale_range: tuple[float, float] = (0.9, 1.1),
    noise_std: float = 0.003,
) -> np.ndarray:
    generator = np.random.default_rng() if rng is None else rng
    values = np.asarray(points, dtype=np.float64)
    if values.shape != (LANDMARK_COUNT, COORD_COUNT):
        raise ValueError(
            f"Landmarks invalides: {values.shape}, attendu={(LANDMARK_COUNT, COORD_COUNT)}"
        )
    width = float(width)
    height = float(height)
    if width <= 0 or height <= 0:
        raise ValueError("Les dimensions doivent etre positives.")

    pixel = values.copy()
    pixel[:, 0] *= width
    pixel[:, 1] *= height

    should_mirror = bool(generator.integers(0, 2)) if mirror is None else bool(mirror)
    if should_mirror:
        pixel[:, 0] = width - pixel[:, 0]

    center = np.array([width / 2.0, height / 2.0], dtype=np.float64)
    angle = float(generator.uniform(-rotation_degrees, rotation_degrees))
    radians = np.deg2rad(angle)
    cosine = float(np.cos(radians))
    sine = float(np.sin(radians))
    matrix = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    scale = float(generator.uniform(scale_range[0], scale_range[1]))
    pixel[:, :2] = (pixel[:, :2] - center) @ matrix.T * scale + center

    pixel[:, 0] /= width
    pixel[:, 1] /= height
    pixel[:, :2] += generator.normal(0.0, noise_std, size=(LANDMARK_COUNT, 2))
    pixel[:, :2] = np.clip(pixel[:, :2], 0.0, 1.0)
    return pixel


def augment_features(
    features: Any,
    rng: np.random.Generator | None = None,
    mirror: bool | None = None,
    rotation_degrees: float = 15.0,
    scale_range: tuple[float, float] = (0.9, 1.1),
    noise_std: float = 0.003,
) -> np.ndarray:
    landmarks = features_to_landmarks(features)
    augmented = augment_landmarks(
        landmarks,
        width=1.0,
        height=1.0,
        rng=rng,
        mirror=mirror,
        rotation_degrees=rotation_degrees,
        scale_range=scale_range,
        noise_std=noise_std,
    )
    return Predictor.extract_features(augmented, 1.0, 1.0)
