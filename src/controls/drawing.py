"""Virtual drawing canvas controlled by hand gestures."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from src.detection.hand_data import HandData
from src.utils import config
from src.utils.helpers import PointSmoother

# (name, BGR colour)
PALETTE = [("Cyan", (238, 211, 34)), ("Purple", (246, 92, 139)), ("Blue", (246, 130, 59)),
           ("Green", (94, 197, 34)), ("Yellow", (21, 204, 250)), ("Red", (68, 68, 239)),
           ("White", (255, 255, 255))]
THICKNESSES = [3, 6, 10, 16]
_BG_BGR = (26, 15, 11)  # dashboard background colour for saved PNGs


class VirtualCanvas:
    """Gesture map:
    Pointing Finger  draw          | Peace Sign   pen up (move without drawing)
    Three Fingers    erase         | Rock Sign    next colour
    Four Fingers     next brush    | Open Palm    hold 1.5 s to clear
    """

    def __init__(self, width: int = 640, height: int = 480, save_dir: Path | str = config.DRAWINGS_DIR) -> None:
        self.save_dir = Path(save_dir)
        self.color_idx, self.thickness = 0, THICKNESSES[1]
        self.canvas = np.zeros((height, width, 3), np.uint8)
        self._lock = threading.Lock()
        self._smoother = PointSmoother(min_alpha=0.35, max_alpha=0.9, speed_ref=80, deadzone=1.0)
        self._prev: tuple[int, int] | None = None
        self._prev_kind = ""
        self._cursor: tuple[int, int, str] | None = None
        self._cursor_radius = 6
        self._last_change = 0.0
        self._palm_since: float | None = None
        self._cleared = False

    # ---- properties / settings --------------------------------------------------------
    @property
    def size(self) -> tuple[int, int]:
        return self.canvas.shape[1], self.canvas.shape[0]

    @property
    def color(self) -> tuple[int, int, int]:
        return PALETTE[self.color_idx][1]

    def resize(self, width: int, height: int) -> None:
        with self._lock:
            self.canvas = cv2.resize(self.canvas, (width, height), interpolation=cv2.INTER_NEAREST)
            self._prev = None

    def set_color(self, idx: int) -> None:
        self.color_idx = idx % len(PALETTE)

    def set_thickness(self, value: int) -> None:
        self.thickness = int(min(max(value, 1), 40))

    def clear(self) -> None:
        with self._lock:
            self.canvas[:] = 0
            self._prev = None

    def reset_stroke(self) -> None:
        """Lift the pen (called when the hand disappears or the mode changes)."""
        self._prev, self._prev_kind, self._cursor = None, "", None
        self._smoother.reset()
        self._palm_since, self._cleared = None, False

    # ---- main per-frame update ----------------------------------------------------------
    def update(self, hand: HandData, gesture: str, now: float | None = None) -> str:
        now = time.monotonic() if now is None else now
        w, h = self.size
        x, y = self._smoother.update(float(hand.norm[8, 0]) * w, float(hand.norm[8, 1]) * h)
        pt = (int(x), int(y))
        action = ""

        if gesture != "Open Palm":
            self._palm_since, self._cleared = None, False

        if gesture == "Pointing Finger":
            self._stroke(pt, "draw", self.color, self.thickness)
            action = "Drawing"
        elif gesture == "Three Fingers":
            self._stroke(pt, "erase", (0, 0, 0), self.thickness * 3)
            action = "Erasing"
        else:
            self._prev = None
            if gesture == "Peace Sign":
                action = "Pen up"
            elif gesture == "Rock Sign" and now - self._last_change > 1.0:
                self.color_idx = (self.color_idx + 1) % len(PALETTE)
                self._last_change = now
                action = f"Colour: {PALETTE[self.color_idx][0]}"
            elif gesture == "Four Fingers" and now - self._last_change > 1.0:
                i = THICKNESSES.index(self.thickness) if self.thickness in THICKNESSES else 0
                self.thickness = THICKNESSES[(i + 1) % len(THICKNESSES)]
                self._last_change = now
                action = f"Brush size: {self.thickness}"
            elif gesture == "Open Palm":
                if self._palm_since is None:
                    self._palm_since = now
                held = now - self._palm_since
                if held >= 1.5 and not self._cleared:
                    self.clear()
                    self._cleared = True
                    action = "Canvas cleared"
                elif not self._cleared:
                    action = f"Hold to clear... {held:.1f}s"
        radius = self.thickness * (3 if gesture == "Three Fingers" else 1)
        self._cursor = (pt[0], pt[1], "erase" if gesture == "Three Fingers" else "draw")
        self._cursor_radius = max(radius // 2, 3)
        return action

    def _stroke(self, pt, kind: str, color, thickness: int) -> None:
        with self._lock:
            if self._prev is not None and self._prev_kind == kind:
                cv2.line(self.canvas, self._prev, pt, color, thickness, cv2.LINE_AA)
            else:
                cv2.circle(self.canvas, pt, max(thickness // 2, 1), color, -1, cv2.LINE_AA)
        self._prev, self._prev_kind = pt, kind

    # ---- rendering / saving -----------------------------------------------------------------
    def overlay(self, frame: np.ndarray) -> None:
        """Blend the drawing onto the camera frame in place and add the palette HUD."""
        with self._lock:
            if frame.shape[:2] != self.canvas.shape[:2]:
                return
            mask = self.canvas.any(axis=2)
            frame[mask] = self.canvas[mask]
        for i, (_, col) in enumerate(PALETTE):
            c = (frame.shape[1] - 24 - 28 * (len(PALETTE) - 1 - i), 22)
            cv2.circle(frame, c, 10, col, -1, cv2.LINE_AA)
            if i == self.color_idx:
                cv2.circle(frame, c, 14, (255, 255, 255), 2, cv2.LINE_AA)
        if self._cursor:
            cx, cy, kind = self._cursor
            cv2.circle(frame, (cx, cy), getattr(self, "_cursor_radius", 6),
                       (255, 255, 255) if kind == "erase" else self.color, 2, cv2.LINE_AA)

    def save(self) -> Path:
        """Save the drawing as a PNG (dark background). Returns the file path."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            out = np.full_like(self.canvas, _BG_BGR)
            mask = self.canvas.any(axis=2)
            out[mask] = self.canvas[mask]
        path = self.save_dir / f"drawing_{time.strftime('%Y%m%d_%H%M%S')}.png"
        ok, buf = cv2.imencode(".png", out)  # imencode+tofile also works with non-ASCII Windows paths
        if not ok:
            raise RuntimeError("PNG encoding failed")
        buf.tofile(str(path))
        return path
