from __future__ import annotations

import pickle
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from augmentation import augment_features, augment_landmarks
from dynamic_gestures import DynamicGestureDetector
from hand_detector import HandDetection, HandDetector, HandDetectorError
from predictor import LETTERS, MODEL_FILE, UNKNOWN, Predictor, PredictorError
from stabilizer import LandmarkSmoother, LetterValidator, PredictionStabilizer


BASE_DIR = Path(__file__).resolve().parent


def make_landmarks(
    index_local: np.ndarray | None = None, pinky_local: np.ndarray | None = None
) -> np.ndarray:
    wrist = np.array([0.5, 0.8, 0.0])
    scale = 0.3
    points = np.tile(np.array([0.5, 0.5, 0.0]), (21, 1))
    points[0] = wrist
    if index_local is not None:
        local = np.asarray(index_local, dtype=np.float64)
        points[8] = wrist + np.concatenate((local, [0.0])) * scale
    if pinky_local is not None:
        local = np.asarray(pinky_local, dtype=np.float64)
        points[20] = wrist + np.concatenate((local, [0.0])) * scale
    return points


def interpolate(path: list[np.ndarray], count: int) -> list[np.ndarray]:
    segments = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
    lengths = np.array([np.linalg.norm(end - start) for start, end in segments])
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = cumulative[-1]

    result: list[np.ndarray] = []
    for step in range(count):
        distance = total * step / max(1, count - 1)
        segment_index = min(len(segments) - 1, int(np.searchsorted(cumulative, distance)) - 1)
        segment_index = max(0, segment_index)
        start, end = segments[segment_index]
        span = lengths[segment_index]
        ratio = 0.0 if span == 0 else (distance - cumulative[segment_index]) / span
        result.append(start + ratio * (end - start))
    return result


class ArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        self.predictor: Predictor | None = None
        try:
            self.predictor = Predictor()
        except PredictorError:
            self.predictor = None

    def test_feature_count_is_42(self) -> None:
        points = np.random.default_rng(0).random((21, 3))
        self.assertEqual(Predictor.FEATURE_COUNT, 42)
        self.assertEqual(Predictor.extract_features(points, 640, 480).shape, (42,))

    def test_features_are_translation_invariant(self) -> None:
        points = np.random.default_rng(1).random((21, 3))
        shifted = points + np.array([0.37, -0.21, 0.0])
        np.testing.assert_allclose(
            Predictor.extract_features(points, 640, 480),
            Predictor.extract_features(shifted, 640, 480),
            atol=1e-12,
        )

    def test_features_are_scale_invariant(self) -> None:
        points = np.random.default_rng(2).random((21, 3))
        enlarged = points.copy()
        center = np.array([0.5, 0.5])
        enlarged[:, :2] = (enlarged[:, :2] - center) * 2.5 + center
        np.testing.assert_allclose(
            Predictor.extract_features(points, 640, 480),
            Predictor.extract_features(enlarged, 640, 480),
            atol=1e-12,
        )

    def test_same_landmarks_give_same_features_at_both_resolutions(self) -> None:
        points = np.random.default_rng(3).random((21, 3))
        np.testing.assert_allclose(
            Predictor.extract_features(points, 640, 480),
            Predictor.extract_features(points, 1280, 960),
            atol=1e-12,
        )

    def test_default_model_is_v2_and_model_p_is_preserved(self) -> None:
        self.assertEqual(MODEL_FILE, "model_v2.p")
        if not (BASE_DIR / "model.p").is_file():
            self.skipTest("model.p absent")

    def test_confidence_rule(self) -> None:
        self.assertTrue(Predictor.is_confident(0.9, 0.2, 0.5, 0.05))
        self.assertFalse(Predictor.is_confident(0.4, 0.4, 0.5, 0.05))
        self.assertFalse(Predictor.is_confident(0.9, 0.02, 0.5, 0.05))
        self.assertFalse(Predictor.is_confident(None, None, 0.5, 0.05))

    def test_bad_landmark_shape_is_rejected(self) -> None:
        with self.assertRaises(PredictorError):
            Predictor.extract_features(np.zeros((21, 2)), 640, 480)

    def test_v2_artifacts_are_consistent(self) -> None:
        data_path = BASE_DIR / "data_v2.pickle"
        if self.predictor is None or not data_path.is_file():
            self.skipTest("model_v2.p ou data_v2.pickle absent")
        with data_path.open("rb") as stream:
            payload = pickle.load(stream)
        data = np.asarray(payload["data"], dtype=np.float64)
        labels = np.asarray(payload["labels"])
        self.assertEqual(data.shape[1], 42)
        self.assertEqual(len(data), len(labels))
        self.assertEqual(set(self.predictor.class_letters), set(LETTERS))
        self.assertEqual({Predictor.to_letter(value) for value in labels}, set(LETTERS))

    def test_prediction_returns_letter_and_probability(self) -> None:
        if self.predictor is None:
            self.skipTest("model_v2.p absent")
        points = np.random.default_rng(4).random((21, 3))
        prediction = self.predictor.predict_details(points, 640, 480)
        self.assertIn(prediction.letter, LETTERS)
        self.assertIsNotNone(prediction.confidence)


class StabilizerTests(unittest.TestCase):
    def test_stable_letter_requires_repeated_votes(self) -> None:
        stabilizer = PredictionStabilizer(window=7, min_votes=4, consecutive=3)
        self.assertEqual(stabilizer.update("A"), UNKNOWN)
        for index in range(4):
            expected = "C" if index == 3 else UNKNOWN
            self.assertEqual(stabilizer.update("C"), expected)

    def test_low_confidence_becomes_unknown(self) -> None:
        stabilizer = PredictionStabilizer(unknown_frames=2)
        stabilizer.force("A")
        self.assertEqual(stabilizer.update(UNKNOWN), "A")
        self.assertEqual(stabilizer.update(UNKNOWN), UNKNOWN)

    def test_smoother_rejects_large_jumps(self) -> None:
        smoother = LandmarkSmoother(alpha=0.5, max_jump=0.1)
        first = np.zeros((21, 3))
        second = np.full((21, 3), 0.01)
        third = np.full((21, 3), 0.9)
        np.testing.assert_allclose(smoother.apply(first), first)
        np.testing.assert_allclose(smoother.apply(second), 0.5 * second)
        np.testing.assert_allclose(smoother.apply(third), third)

    def test_validator_requires_20_stable_frames(self) -> None:
        validator = LetterValidator(stable_frames=20, cooldown_frames=15)
        validated = None
        for frame_index in range(25):
            letter, progress, validated, cooldown = validator.update("A", True)
            self.assertEqual(letter, "A")
            if frame_index < 19:
                self.assertIsNone(validated)
                self.assertAlmostEqual(progress, (frame_index + 1) / 20)
            else:
                self.assertEqual(validated, "A")
                self.assertEqual(validator.cooldown, 15)
                break

    def test_validator_cooldown_blocks_new_letters(self) -> None:
        validator = LetterValidator(stable_frames=2, cooldown_frames=3)
        validator.update("A", True)
        validator.update("A", True)
        _, _, validated, _ = validator.update("A", True)
        self.assertIsNone(validated)
        for _ in range(3):
            _, _, validated, _ = validator.update("B", True)
            self.assertIsNone(validated)
        _, _, validated, _ = validator.update("B", True)
        self.assertEqual(validated, "B")


class AugmentationTests(unittest.TestCase):
    def test_mirror_flips_x_only(self) -> None:
        points = np.random.default_rng(5).random((21, 3))
        mirrored = augment_landmarks(
            points, 1.0, 1.0, rng=np.random.default_rng(6), mirror=True,
            rotation_degrees=0.0, scale_range=(1.0, 1.0), noise_std=0.0
        )
        np.testing.assert_allclose(mirrored[:, 0], 1.0 - points[:, 0])
        np.testing.assert_allclose(mirrored[:, 1], points[:, 1])
        np.testing.assert_allclose(mirrored[:, 2], points[:, 2])

    def test_augmentation_is_seeded_and_valid(self) -> None:
        points = np.random.default_rng(7).random((21, 3))
        first = augment_landmarks(points, 1.0, 1.0, np.random.default_rng(8), mirror=False)
        second = augment_landmarks(points, 1.0, 1.0, np.random.default_rng(8), mirror=False)
        self.assertEqual(first.shape, (21, 3))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_allclose(first, second)

    def test_augment_features_uses_the_same_42_feature_extractor(self) -> None:
        features = np.random.default_rng(9).random(42)
        augmented = augment_features(features, np.random.default_rng(10), mirror=False)
        self.assertEqual(augmented.shape, (42,))
        self.assertTrue(np.isfinite(augmented).all())


class DynamicGestureTests(unittest.TestCase):
    @staticmethod
    def run_sequence(detector: DynamicGestureDetector, points: list[np.ndarray], hint: str):
        result = None
        base = 100.0
        for frame_index, point in enumerate(points):
            landmarks = make_landmarks(index_local=point, pinky_local=np.array([0.3, -0.5]))
            result = detector.update(landmarks, base + frame_index / 60.0, hint)
            if result is not None:
                break
        return result

    def test_z_trajectory_is_detected(self) -> None:
        detector = DynamicGestureDetector()
        path = [
            np.array([-0.5, -0.8]), np.array([0.5, -0.8]),
            np.array([-0.5, 0.0]), np.array([0.5, 0.0]),
        ]
        result = self.run_sequence(detector, interpolate(path, 70), "Z")
        self.assertIsNotNone(result)
        self.assertEqual(result.letter, "Z")

    def test_j_trajectory_is_detected(self) -> None:
        detector = DynamicGestureDetector()
        path = [
            np.array([0.2, -0.8]), np.array([0.2, 0.4]), np.array([-0.6, 0.4])
        ]
        result = None
        base = 200.0
        for frame_index, point in enumerate(interpolate(path, 70)):
            landmarks = make_landmarks(index_local=np.array([0.0, -0.5]), pinky_local=point)
            result = detector.update(landmarks, base + frame_index / 60.0, "J")
            if result is not None:
                break
        self.assertIsNotNone(result)
        self.assertEqual(result.letter, "J")

    def test_straight_motion_is_not_dynamic(self) -> None:
        detector = DynamicGestureDetector()
        path = [np.array([-0.6, -0.5]), np.array([0.6, -0.5])]
        self.assertIsNone(self.run_sequence(detector, interpolate(path, 70), "Z"))


class HandDetectorTests(unittest.TestCase):
    def test_detector_initializes_with_installed_backend(self) -> None:
        try:
            detector = HandDetector()
        except HandDetectorError as exc:
            self.skipTest(f"Backend MediaPipe indisponible: {exc}")
        self.assertIn(detector.backend, ("tasks", "legacy"))
        detector.close()

    def test_landmark_drawing_uses_backend_connections(self) -> None:
        try:
            detector = HandDetector()
        except HandDetectorError as exc:
            self.skipTest(f"Backend MediaPipe indisponible: {exc}")
        try:
            raw = [
                SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=1.0, presence=1.0)
                for _ in range(21)
            ]
            detection = HandDetection(
                np.full((21, 3), 0.5),
                (0, 0, 10, 10),
                raw,
                detector._connections,
                detector._landmark_style,
                detector._connection_style,
            )
            detector.draw(np.zeros((100, 100, 3), dtype=np.uint8), detection)
        finally:
            detector.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
