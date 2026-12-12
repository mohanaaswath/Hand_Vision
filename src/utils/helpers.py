"""Small shared helpers: logging, FPS counter and cursor smoothing."""
from __future__ import annotations

import logging
import math
import time


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def distance(a, b) -> float:
    """2-D Euclidean distance between two points."""
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


class FPSCounter:
    """Exponentially smoothed frames-per-second estimate."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = smoothing
        self.fps = 0.0
        self._last: float | None = None

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is not None and now > self._last:
            inst = 1.0 / (now - self._last)
            self.fps = inst if self.fps == 0 else self.smoothing * self.fps + (1 - self.smoothing) * inst
        self._last = now
        return self.fps


class PointSmoother:
    """Speed-adaptive exponential smoothing for 2-D points.

    Slow movements are smoothed heavily (removes hand tremor); fast movements
    are smoothed lightly (keeps the cursor responsive).
    """

    def __init__(self, min_alpha=0.15, max_alpha=0.85, speed_ref=120.0, deadzone=1.5) -> None:
        self.min_alpha, self.max_alpha = min_alpha, max_alpha
        self.speed_ref, self.deadzone = speed_ref, deadzone
        self._p: tuple[float, float] | None = None

    def update(self, x: float, y: float) -> tuple[float, float]:
        if self._p is None:
            self._p = (x, y)
            return self._p
        px, py = self._p
        speed = math.hypot(x - px, y - py)
        if speed < self.deadzone:
            return self._p
        t = min(1.0, speed / self.speed_ref)
        a = self.min_alpha + (self.max_alpha - self.min_alpha) * t
        self._p = (px + a * (x - px), py + a * (y - py))
        return self._p

    def reset(self) -> None:
        self._p = None
