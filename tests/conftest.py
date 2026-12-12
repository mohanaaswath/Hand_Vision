"""Synthetic hand-landmark builders shared by the tests (no webcam needed)."""
from __future__ import annotations

import numpy as np
import pytest

from src.detection.hand_data import HandData

_BASES = {"index": (5, 0.42, 0.65), "middle": (9, 0.50, 0.62), "ring": (13, 0.58, 0.65), "pinky": (17, 0.66, 0.70)}


def make_hand(index=False, middle=False, ring=False, pinky=False, thumb="curled", pinch=False) -> np.ndarray:
    """Return (21, 3) normalised landmarks (y grows downwards, like an image)."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = (0.5, 0.9, 0)
    pts[1], pts[2] = (0.45, 0.85, 0), (0.40, 0.78, 0)
    thumbs = {"out": ((0.35, 0.72), (0.30, 0.66)), "up": ((0.41, 0.64), (0.42, 0.52)),
              "down": ((0.38, 0.90), (0.36, 1.02)), "curled": ((0.42, 0.75), (0.50, 0.72))}
    (pts[3, 0], pts[3, 1]), (pts[4, 0], pts[4, 1]) = thumbs[thumb]
    for (name, ext) in zip(_BASES, (index, middle, ring, pinky)):
        base, mx, my = _BASES[name]
        pts[base] = (mx, my, 0)
        if ext:
            pts[base + 1], pts[base + 2], pts[base + 3] = (mx, my - .08, 0), (mx, my - .14, 0), (mx, my - .20, 0)
        else:
            pts[base + 1], pts[base + 2], pts[base + 3] = (mx, my - .06, 0), (mx, my + .02, 0), (mx, my + .05, 0)
    if pinch:
        pts[3] = (0.40, 0.72, 0)
        pts[4] = pts[8] + np.array([0.02, 0.01, 0], dtype=np.float32)
    return pts


GESTURE_HANDS = {
    "Open Palm": dict(index=True, middle=True, ring=True, pinky=True, thumb="out"),
    "Closed Fist": dict(),
    "Thumbs Up": dict(thumb="up"),
    "Thumbs Down": dict(thumb="down"),
    "Peace Sign": dict(index=True, middle=True),
    "OK Sign": dict(middle=True, ring=True, pinky=True, pinch=True),
    "Pointing Finger": dict(index=True),
    "Three Fingers": dict(index=True, middle=True, ring=True),
    "Four Fingers": dict(index=True, middle=True, ring=True, pinky=True),
    "Rock Sign": dict(index=True, pinky=True),
}


def hand_data(norm: np.ndarray, label: str = "Right") -> HandData:
    return HandData(label, 0.99, norm.copy(), norm.copy(), None)


class FakeBackend:
    """Stands in for PyAutoGUI and records calls."""
    KEYBOARD_KEYS = ["playpause", "f5", "volumeup", "volumedown", "left", "right", "ctrl", "s"]

    def __init__(self):
        self.calls = []

    def size(self):
        return (1920, 1080)

    def moveTo(self, x, y): self.calls.append(("moveTo", x, y))
    def click(self): self.calls.append(("click",))
    def press(self, k): self.calls.append(("press", k))
    def hotkey(self, *k): self.calls.append(("hotkey", *k))
    def scroll(self, n): self.calls.append(("scroll", n))


@pytest.fixture
def backend():
    return FakeBackend()
