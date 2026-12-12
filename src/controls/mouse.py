"""Virtual mouse: index finger moves the cursor, thumb+index pinch clicks."""
from __future__ import annotations

import time

import numpy as np

from src.controls.input_backend import get_backend
from src.detection.hand_data import HandData
from src.recognition.rules import finger_states, pinch_ratio
from src.utils.helpers import PointSmoother


class VirtualMouse:
    def __init__(self, backend=None, frame_margin: float = 0.18, click_cooldown: float = 0.5,
                 pinch_on: float = 0.22, pinch_off: float = 0.38, boundary: int = 5) -> None:
        """
        frame_margin   - fraction of the camera frame ignored on each side; the remaining
                         "active box" maps to the whole screen (so you can reach edges).
        click_cooldown - minimum seconds between two clicks.
        pinch_on/off   - pinch ratio thresholds with hysteresis (click when < on, re-arm when > off).
        boundary       - pixels kept clear of the screen edge (also avoids PyAutoGUI fail-safe corners).
        """
        self.backend = backend if backend is not None else get_backend()
        self.frame_margin, self.click_cooldown = frame_margin, click_cooldown
        self.pinch_on, self.pinch_off, self.boundary = pinch_on, pinch_off, boundary
        size = self.backend.size() if self.backend is not None else (1920, 1080)
        self.screen_w, self.screen_h = int(size[0]), int(size[1])
        self._smoother = PointSmoother()
        self._pinching = False
        self._last_click = float("-inf")

    def reset(self) -> None:
        self._smoother.reset()
        self._pinching = False

    def _to_screen(self, nx: float, ny: float) -> tuple[int, int]:
        m = self.frame_margin
        x = float(np.interp(nx, [m, 1 - m], [0, self.screen_w - 1]))
        y = float(np.interp(ny, [m, 1 - m], [0, self.screen_h - 1]))
        sx, sy = self._smoother.update(x, y)
        b = self.boundary
        return (int(min(max(sx, b), self.screen_w - 1 - b)),
                int(min(max(sy, b), self.screen_h - 1 - b)))

    def update(self, hand: HandData, now: float | None = None) -> str:
        """Process one frame. Returns a short status string for the HUD."""
        if self.backend is None:
            return "Mouse unavailable (PyAutoGUI missing)"
        now = time.monotonic() if now is None else now
        lm = hand.lm
        ratio = pinch_ratio(lm)

        # Hysteresis: pinching starts below pinch_on and ends above pinch_off.
        if ratio < self.pinch_on:
            pinching = True
        elif ratio > self.pinch_off:
            pinching = False
        else:
            pinching = self._pinching

        _, i, m, r, p = finger_states(lm)
        fist = not (i or m or r or p)  # a closed fist pauses the mouse and never clicks

        action = ""
        if pinching and not self._pinching and not fist:   # rising edge = one click per pinch
            if now - self._last_click >= self.click_cooldown:
                self.backend.click()
                self._last_click = now
                action = "Left click"
            else:
                action = "Click blocked (cooldown)"
        self._pinching = pinching

        if fist:
            self._smoother.reset()
            return "Paused (closed fist)"
        if pinching or ratio < self.pinch_off:
            return action or "Pinch - cursor locked"  # freeze cursor so clicks land accurately

        x, y = self._to_screen(float(hand.norm[8, 0]), float(hand.norm[8, 1]))
        self.backend.moveTo(x, y)
        return "Moving cursor"
