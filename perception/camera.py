"""Threaded camera frame grabber and synthetic test camera."""

from __future__ import annotations

import threading
import time
from typing import Any

import cv2
import numpy as np


class CameraStream:
    """Non-blocking camera reader wrapping OpenCV VideoCapture."""

    def __init__(
        self,
        source: int | str = 0,
        width: int = 960,
        height: int = 540,
        flip_horizontal: bool = True,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.flip_horizontal = flip_horizontal
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._running = False
        self._thread: threading.Thread | None = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return True

    def _reader_loop(self) -> None:
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self.flip_horizontal:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self._frame = frame

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class SyntheticCamera:
    """Fallback synthetic camera generating a moving test frame when no webcam is present."""

    def __init__(self, width: int = 960, height: int = 540) -> None:
        self.width = width
        self.height = height
        self._tick = 0

    def open(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        self._tick += 1
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:] = (26, 30, 38)
        # Moving simulated person silhouette for offline CV testing
        cx = int(self.width * 0.5 + np.sin(self._tick * 0.04) * (self.width * 0.22))
        cy = int(self.height * 0.54)
        cv2.circle(frame, (cx, cy - 85), 28, (200, 210, 220), -1)
        cv2.rectangle(frame, (cx - 38, cy - 52), (cx + 38, cy + 95), (160, 185, 210), -1)
        cv2.putText(
            frame,
            "SYNTHETIC CAMERA (NO WEBCAM)",
            (20, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (130, 200, 255),
            2,
        )
        return True, frame

    def close(self) -> None:
        return None


def create_camera(cfg: dict[str, Any]) -> CameraStream | SyntheticCamera:
    cam = CameraStream(
        source=cfg.get("source", 0),
        width=int(cfg.get("width", 960)),
        height=int(cfg.get("height", 540)),
        flip_horizontal=bool(cfg.get("flip_horizontal", True)),
    )
    if cam.open():
        return cam
    return SyntheticCamera(
        width=int(cfg.get("width", 960)),
        height=int(cfg.get("height", 540)),
    )
