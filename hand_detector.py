from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections

    TASKS_AVAILABLE = True
except Exception:
    mp = None
    BaseOptions = None
    vision = None
    HandLandmarksConnections = None
    TASKS_AVAILABLE = False

try:
    if mp is not None and hasattr(mp, "solutions"):
        legacy_hands = mp.solutions.hands
        legacy_drawing = mp.solutions.drawing_utils
        legacy_styles = mp.solutions.drawing_styles
        LEGACY_AVAILABLE = True
    else:
        legacy_hands = None
        legacy_drawing = None
        legacy_styles = None
        LEGACY_AVAILABLE = False
except Exception:
    legacy_hands = None
    legacy_drawing = None
    legacy_styles = None
    LEGACY_AVAILABLE = False


MODEL_FILE = "hand_landmarker.task"
LANDMARK_COUNT = 21
COORD_COUNT = 3

if TASKS_AVAILABLE:
    TASKS_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS
else:
    TASKS_CONNECTIONS = []


class HandDetectorError(RuntimeError):
    pass


@dataclass(frozen=True)
class HandDetection:
    landmarks: np.ndarray
    bbox: tuple[int, int, int, int]
    raw_landmarks: Any
    connections: Any
    landmark_style: Any
    connection_style: Any


class HandDetector:
    def __init__(
        self,
        model_path: str | Path | None = None,
        min_confidence: float = 0.3,
        max_hands: int = 1,
        video: bool = False,
    ):
        path = Path(model_path) if model_path else Path(__file__).resolve().with_name(MODEL_FILE)
        self.backend: str | None = None
        self.video_mode = False
        self.video_notice = ""
        self._last_timestamp_ms = -1
        self._landmarker: Any = None
        self._hands: Any = None
        self._drawing: Any = None
        self._connections: Any = None
        self._landmark_style: Any = None
        self._connection_style: Any = None

        if TASKS_AVAILABLE:
            if not path.is_file():
                raise HandDetectorError(
                    f"Modele MediaPipe introuvable: {path}. "
                    "Telechargez hand_landmarker.task ou utilisez une version MediaPipe avec solutions.hands."
                )
            wants_video = video and hasattr(vision.HandLandmarker, "detect_for_video")
            if video and not wants_video:
                self.video_notice = "MediaPipe sans detect_for_video : mode IMAGE conservé."
            running_mode = vision.RunningMode.VIDEO if wants_video else vision.RunningMode.IMAGE
            try:
                options = vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(path)),
                    running_mode=running_mode,
                    num_hands=max_hands,
                    min_hand_detection_confidence=min_confidence,
                    min_hand_presence_confidence=min_confidence,
                )
                self._landmarker = vision.HandLandmarker.create_from_options(options)
                self.video_mode = wants_video
                self.backend = "tasks"
                self._drawing = vision.drawing_utils
                self._connections = TASKS_CONNECTIONS
                self._landmark_style = vision.drawing_styles.get_default_hand_landmarks_style()
                self._connection_style = vision.drawing_styles.get_default_hand_connections_style()
                return
            except Exception as exc:
                if not LEGACY_AVAILABLE:
                    raise HandDetectorError(
                        "Echec d'initialisation MediaPipe Tasks "
                        f"(mediapipe={getattr(mp, '__version__', 'inconnu')}): {exc}"
                    ) from exc
                self._landmarker = None

        if LEGACY_AVAILABLE:
            try:
                self._hands = legacy_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=max_hands,
                    min_detection_confidence=min_confidence,
                    min_tracking_confidence=min_confidence,
                )
                if video:
                    self.video_notice = "Backend legacy sans mode vidéo : mode IMAGE conservé."
                self.backend = "legacy"
                self._drawing = legacy_drawing
                self._connections = legacy_hands.HAND_CONNECTIONS
                self._landmark_style = legacy_styles.get_default_hand_landmarks_style()
                self._connection_style = legacy_styles.get_default_hand_connections_style()
                return
            except Exception as exc:
                raise HandDetectorError(
                    f"Echec d'initialisation MediaPipe legacy: {exc}"
                ) from exc

        raise HandDetectorError(
            "Aucun backend MediaPipe disponible. Installez mediapipe>=0.10.20 "
            "et fournissez hand_landmarker.task."
        )

    @staticmethod
    def _to_points(raw_landmarks: Any) -> np.ndarray | None:
        try:
            points = np.array(
                [(item.x, item.y, item.z) for item in raw_landmarks], dtype=np.float64
            )
        except Exception:
            return None
        if points.shape != (LANDMARK_COUNT, COORD_COUNT) or not np.isfinite(points).all():
            return None
        return points

    def _next_timestamp_ms(self, timestamp_ms: int | None = None) -> int:
        value = int(time.perf_counter() * 1000) if timestamp_ms is None else int(timestamp_ms)
        if value <= self._last_timestamp_ms:
            value = self._last_timestamp_ms + 1
        self._last_timestamp_ms = value
        return value

    def detect(self, frame: np.ndarray, timestamp_ms: int | None = None) -> list[HandDetection]:
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        height, width = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        raw_landmarks: Any = None
        if self.backend == "tasks":
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            if self.video_mode:
                result = self._landmarker.detect_for_video(image, self._next_timestamp_ms(timestamp_ms))
            else:
                result = self._landmarker.detect(image)
            if result.hand_landmarks:
                raw_landmarks = result.hand_landmarks[0]
        elif self.backend == "legacy":
            result = self._hands.process(frame_rgb)
            if result.multi_hand_landmarks:
                raw_landmarks = result.multi_hand_landmarks[0].landmark

        if raw_landmarks is None:
            return []

        points = self._to_points(raw_landmarks)
        if points is None:
            return []

        x1 = int(np.clip(points[:, 0].min() * width - 10, 0, width - 1))
        y1 = int(np.clip(points[:, 1].min() * height - 10, 0, height - 1))
        x2 = int(np.clip(points[:, 0].max() * width + 10, 0, width - 1))
        y2 = int(np.clip(points[:, 1].max() * height + 10, 0, height - 1))

        return [
            HandDetection(
                points,
                (x1, y1, x2, y2),
                raw_landmarks,
                self._connections,
                self._landmark_style,
                self._connection_style,
            )
        ]

    def draw(self, frame: np.ndarray, detection: HandDetection) -> None:
        if self._drawing is None:
            return
        self._drawing.draw_landmarks(
            frame,
            detection.raw_landmarks,
            detection.connections,
            detection.landmark_style,
            detection.connection_style,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
