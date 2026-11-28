from __future__ import annotations

import time
from collections import Counter
from collections import deque
from typing import Callable

import numpy as np

from predictor import UNKNOWN


class LandmarkSmoother:
    def __init__(self, alpha: float = 0.45, max_jump: float = 0.25):
        self.alpha = float(alpha)
        self.max_jump = float(max_jump)
        self._previous: np.ndarray | None = None

    def reset(self) -> None:
        self._previous = None

    def apply(self, landmarks: np.ndarray) -> np.ndarray:
        points = np.asarray(landmarks, dtype=np.float64)
        if (
            self._previous is None
            or self._previous.shape != points.shape
            or float(np.max(np.abs(points - self._previous))) > self.max_jump
        ):
            self._previous = points.copy()
            return points
        smoothed = self.alpha * points + (1.0 - self.alpha) * self._previous
        self._previous = smoothed.copy()
        return smoothed


class PredictionStabilizer:
    def __init__(
        self,
        window: int = 7,
        min_votes: int = 4,
        consecutive: int = 3,
        unknown_frames: int = 2,
    ):
        self.window = int(window)
        self.min_votes = int(min_votes)
        self.consecutive = int(consecutive)
        self.unknown_frames = int(unknown_frames)
        self._history: deque[str] = deque(maxlen=self.window)
        self._stable = UNKNOWN
        self._candidate: str | None = None
        self._streak = 0
        self._unknown_streak = 0

    def force(self, letter: str) -> None:
        self._stable = letter
        self._history.clear()
        self._candidate = letter
        self._streak = 0
        self._unknown_streak = 0

    def reset(self) -> None:
        self.force(UNKNOWN)

    def update(self, letter: str) -> str:
        self._history.append(letter)

        if letter == UNKNOWN:
            self._candidate = None
            self._streak = 0
            self._unknown_streak += 1
            if self._stable != UNKNOWN and self._unknown_streak >= self.unknown_frames:
                self._stable = UNKNOWN
            return self._stable

        self._unknown_streak = 0
        if letter == self._candidate:
            self._streak += 1
        else:
            self._candidate = letter
            self._streak = 1

        if letter == self._stable:
            return self._stable

        best, count = Counter(self._history).most_common(1)[0]
        if best != UNKNOWN and count >= self.min_votes and self._streak >= self.consecutive:
            self._stable = best
        return self._stable


class LetterValidator:
    def __init__(self, stable_frames: int = 20, cooldown_frames: int = 15):
        self.stable_frames = int(stable_frames)
        self.cooldown_frames = int(cooldown_frames)
        self._letter = UNKNOWN
        self._streak = 0
        self._cooldown = 0

    @property
    def progress(self) -> float:
        if self.stable_frames <= 0:
            return 1.0
        return min(1.0, self._streak / self.stable_frames)

    @property
    def streak(self) -> int:
        return self._streak

    @property
    def cooldown(self) -> int:
        return self._cooldown

    def accept(self, letter: str) -> None:
        self._letter = letter
        self._streak = 0
        self._cooldown = self.cooldown_frames

    def update(self, letter: str, confident: bool) -> tuple[str, float, str | None, bool]:
        if self._cooldown > 0:
            self._cooldown -= 1
            return letter, 0.0, None, True

        if not confident or letter == UNKNOWN:
            self._letter = UNKNOWN
            self._streak = 0
            return letter, 0.0, None, False

        if letter == self._letter:
            self._streak += 1
        else:
            self._letter = letter
            self._streak = 1

        validated: str | None = None
        if self._streak >= self.stable_frames:
            validated = letter
            self._streak = 0
            self._cooldown = self.cooldown_frames
        return letter, self.progress, validated, False


class TimedLetterValidator:
    def __init__(
        self,
        stable_seconds: float = 0.7,
        cooldown_seconds: float = 0.4,
        clock: Callable[[], float] | None = None,
    ):
        self.stable_seconds = max(0.01, float(stable_seconds))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock or time.perf_counter
        self._letter = UNKNOWN
        self._start: float | None = None
        self._cooldown_until = 0.0
        self._validated = False

    def reset(self) -> None:
        self._letter = UNKNOWN
        self._start = None
        self._cooldown_until = 0.0
        self._validated = False

    @property
    def progress(self) -> float:
        if self._start is None:
            return 0.0
        elapsed = self._clock() - self._start
        return max(0.0, min(1.0, elapsed / self.stable_seconds))

    def update(
        self, letter: str, confident: bool, now: float | None = None
    ) -> tuple[str, float, str | None, bool]:
        moment = float(self._clock()) if now is None else float(now)
        if moment < self._cooldown_until:
            return letter, 0.0, None, True

        usable = bool(confident) and letter != UNKNOWN
        if not usable or letter != self._letter:
            self._letter = letter if usable else UNKNOWN
            self._start = moment if usable else None
            self._validated = False
            return letter, 0.0, None, False

        if self._validated:
            return letter, 1.0, None, False
        if self._start is None:
            self._start = moment

        elapsed = moment - self._start
        if elapsed >= self.stable_seconds:
            self._validated = True
            self._start = None
            self._cooldown_until = moment + self.cooldown_seconds
            return letter, 1.0, letter, False
        return letter, max(0.0, min(1.0, elapsed / self.stable_seconds)), None, False
