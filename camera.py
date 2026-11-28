from __future__ import annotations

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        self.index = index
        self.width = width
        self.height = height
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        candidates = [self.index] + [i for i in range(4) if i != self.index]
        dshow = getattr(cv2, "CAP_DSHOW", 0)

        for index in candidates:
            capture = cv2.VideoCapture(index, dshow)
            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(index)
            if capture.isOpened():
                if self.width:
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                if self.height:
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self._capture = capture
                self.index = index
                return
            capture.release()

        raise CameraError("Aucune webcam accessible (indices 0 a 3 testes).")

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def read(self) -> np.ndarray:
        if not self.is_open or self._capture is None:
            raise CameraError("La webcam n'est pas ouverte.")
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise CameraError("Impossible de lire une image depuis la webcam.")
        return frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> Camera:
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()
