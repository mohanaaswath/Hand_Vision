"""Webcam wrapper with Windows-friendly backend fallbacks."""
from __future__ import annotations

import logging
import os

import cv2

logger = logging.getLogger(__name__)


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480) -> None:
        self.index, self.width, self.height = index, width, height
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        """Try several capture backends. Returns False instead of raising."""
        if os.name == "nt":
            attempts = [(cv2.CAP_DSHOW, True), (cv2.CAP_DSHOW, False), (cv2.CAP_MSMF, False), (cv2.CAP_ANY, False)]
        else:
            attempts = [(cv2.CAP_ANY, False)]
        for backend, mjpg in attempts:
            try:
                cap = cv2.VideoCapture(self.index, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                if mjpg:  # MJPG gives much higher FPS on many USB webcams
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, _ = cap.read()
                if ok:
                    self._cap = cap
                    return True
                cap.release()
            except Exception as exc:  # noqa: BLE001 - driver errors vary widely
                logger.warning("Camera backend %s failed: %s", backend, exc)
        logger.error("No working webcam found at index %d", self.index)
        return False

    def read(self):
        if self._cap is None:
            return False, None
        try:
            return self._cap.read()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Camera read failed: %s", exc)
            return False, None

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
