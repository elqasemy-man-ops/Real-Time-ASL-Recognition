from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DynamicGesture:
    letter: str
    score: float
    duration: float


@dataclass(frozen=True)
class _Frame:
    time: float
    index: np.ndarray
    pinky: np.ndarray
    hint: str | None


class DynamicGestureDetector:
    WRIST = 0
    INDEX_TIP = 8
    PINKY_TIP = 20

    def __init__(
        self,
        window_seconds: float = 1.6,
        min_duration: float = 0.22,
        max_duration: float = 1.8,
        min_index_path: float = 0.9,
        min_pinky_path: float = 0.7,
        cooldown: float = 0.9,
        require_hint: bool = True,
    ):
        self.window_seconds = float(window_seconds)
        self.min_duration = float(min_duration)
        self.max_duration = float(max_duration)
        self.min_index_path = float(min_index_path)
        self.min_pinky_path = float(min_pinky_path)
        self.cooldown = float(cooldown)
        self.require_hint = bool(require_hint)
        self._frames: deque[_Frame] = deque()
        self._cooldown_until = 0.0

    def reset(self) -> None:
        self._frames.clear()
        self._cooldown_until = 0.0

    def update(self, landmarks: Any, now: float, hint: str | None = None) -> DynamicGesture | None:
        points = np.asarray(landmarks, dtype=np.float64)
        if points.shape != (21, 3) or not np.isfinite(points).all():
            return None

        wrist = points[self.WRIST]
        scale = float(np.max(np.linalg.norm(points[1:] - wrist, axis=1)))
        if scale < 0.02:
            self._frames.clear()
            return None

        local = (points - wrist) / scale
        safe_hint = hint if hint in ("J", "Z") else None
        self._frames.append(
            _Frame(
                float(now),
                local[self.INDEX_TIP, :2].copy(),
                local[self.PINKY_TIP, :2].copy(),
                safe_hint,
            )
        )
        self._prune(now)

        if now < self._cooldown_until:
            return None

        candidates = [gesture for gesture in (self._detect_z(), self._detect_j()) if gesture]
        if not candidates:
            return None

        best = max(candidates, key=lambda item: item.score)
        self._cooldown_until = now + self.cooldown
        self._frames.clear()
        return best

    def _prune(self, now: float) -> None:
        while self._frames and now - self._frames[0].time > self.window_seconds:
            self._frames.popleft()

    def _duration(self) -> float:
        return self._frames[-1].time - self._frames[0].time

    def _hint_ok(self, letter: str) -> bool:
        if not self.require_hint:
            return True
        return any(frame.hint == letter for frame in self._frames)

    @staticmethod
    def _path(attribute: str, frames: deque[_Frame]) -> tuple[np.ndarray, float]:
        points = np.array([getattr(frame, attribute) for frame in frames], dtype=np.float64)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        return points, float(lengths.sum())

    @staticmethod
    def _segments(points: np.ndarray) -> list[np.ndarray] | None:
        cumulative = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
        )
        total = float(cumulative[-1])
        if total <= 0:
            return None

        first = int(np.searchsorted(cumulative, total / 3.0))
        second = int(np.searchsorted(cumulative, 2.0 * total / 3.0))
        first = max(1, min(first, len(points) - 1))
        second = max(first + 1, min(second, len(points) - 1))

        parts = (points[: first + 1], points[first : second + 1], points[second:])
        vectors: list[np.ndarray] = []
        for part in parts:
            if len(part) < 2:
                return None
            window = max(1, len(part) // 3)
            head = part[:window].mean(axis=0)
            tail = part[-window:].mean(axis=0)
            vectors.append(tail - head)
        return vectors

    def _detect_z(self) -> DynamicGesture | None:
        if len(self._frames) < 5:
            return None
        duration = self._duration()
        if not self.min_duration <= duration <= self.max_duration:
            return None

        points, path_length = self._path("index", self._frames)
        if path_length < self.min_index_path:
            return None
        vectors = self._segments(points)
        if vectors is None:
            return None

        first, second, third = vectors
        if abs(first[0]) < 0.15 or abs(third[0]) < 0.15 or abs(second[1]) < 0.15:
            return None
        if abs(first[0]) <= 1.8 * abs(first[1]):
            return None
        if abs(third[0]) <= 1.8 * abs(third[1]):
            return None
        if np.sign(first[0]) != np.sign(third[0]):
            return None
        if np.sign(second[0]) == np.sign(first[0]):
            return None
        if abs(second[1]) <= 0.35 * abs(second[0]):
            return None
        if not self._hint_ok("Z"):
            return None

        score = min(abs(first[0]), abs(third[0]), abs(second[1])) / 0.6
        return DynamicGesture("Z", float(min(1.0, score)), duration)

    def _detect_j(self) -> DynamicGesture | None:
        if len(self._frames) < 5:
            return None
        duration = self._duration()
        if not self.min_duration <= duration <= self.max_duration:
            return None

        pinky_points, pinky_path = self._path("pinky", self._frames)
        _, index_path = self._path("index", self._frames)
        if pinky_path < self.min_pinky_path or pinky_path < 1.4 * index_path:
            return None
        vectors = self._segments(pinky_points)
        if vectors is None:
            return None

        first, second, third = vectors
        if abs(first[1]) < 0.2 or abs(third[0]) < 0.2:
            return None
        if abs(first[1]) <= 1.5 * abs(first[0]):
            return None
        if abs(third[0]) <= 1.5 * abs(third[1]):
            return None

        first_norm = float(np.linalg.norm(first))
        third_norm = float(np.linalg.norm(third))
        if first_norm == 0 or third_norm == 0:
            return None
        cosine = float(np.dot(first, third) / (first_norm * third_norm))
        if cosine > float(np.cos(np.deg2rad(50.0))):
            return None

        net = float(np.linalg.norm(pinky_points[-1] - pinky_points[0]))
        if net >= 0.9 * pinky_path:
            return None
        if not self._hint_ok("J"):
            return None

        score = min(abs(first[1]), abs(third[0]), pinky_path - net) / 0.6
        return DynamicGesture("J", float(min(1.0, score)), duration)
