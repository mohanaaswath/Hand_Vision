"""System control: scroll, volume, brightness, slide navigation, shortcuts.

SAFETY: this class only acts when the engine is in "System Control" mode, which
the user must enable explicitly (with a confirmation dialog in the GUI).

Gesture map (default):
  Thumbs Up / Down  volume up / down       Peace Sign + move hand up/down  scroll
  Rock Sign + up/down  brightness          Open Palm swipe left/right      previous/next slide
  Any gesture listed in SHORTCUTS, held 0.8 s, fires its keyboard shortcut.
"""
from __future__ import annotations

import json
import logging
import time
from collections import deque

from src.controls.input_backend import get_backend
from src.detection.hand_data import HandData
from src.utils import config

logger = logging.getLogger(__name__)

DEFAULT_SHORTCUTS = {"OK Sign": ["playpause"], "Three Fingers": ["f5"]}
# Key combinations that are never allowed, even if listed in shortcuts.json
BLOCKED = [{"alt", "f4"}, {"ctrl", "alt", "delete"}, {"win", "l"}, {"ctrl", "shift", "esc"}]


def load_shortcuts(path=config.SHORTCUTS_FILE, backend=None) -> dict[str, list[str]]:
    """Defaults, optionally overridden by shortcuts.json: {"Gesture": ["ctrl", "s"]}."""
    shortcuts = {k: list(v) for k, v in DEFAULT_SHORTCUTS.items()}
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for gesture, keys in data.items():
                keys = [str(k).lower() for k in keys]
                if set(keys) in BLOCKED:
                    logger.warning("Shortcut %s for %s is blocked", keys, gesture)
                    continue
                valid = getattr(backend, "KEYBOARD_KEYS", None)
                if valid is not None and any(k not in valid for k in keys):
                    logger.warning("Unknown key in shortcut %s for %s", keys, gesture)
                    continue
                shortcuts[gesture] = keys
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read %s: %s", path, exc)
    return shortcuts


class SystemController:
    def __init__(self, backend=None, shortcuts: dict | None = None, hold_time: float = 0.8) -> None:
        self.backend = backend if backend is not None else get_backend()
        self.shortcuts = shortcuts if shortcuts is not None else load_shortcuts(backend=self.backend)
        self.hold_time = hold_time
        self.scroll_gain = 60.0       # scroll clicks per full frame-height of hand motion
        self.brightness_gain = 120.0  # percent per full frame-height of hand motion
        self.brightness_supported: bool | None = None
        self._brightness: int | None = None
        self.reset()

    def reset(self) -> None:
        self._scroll_ref = None
        self._scroll_acc = 0.0
        self._bright_ref = None
        self._bright_acc = 0.0
        self._last_bright = 0.0
        self._swipe: deque[tuple[float, float]] = deque()
        self._last_swipe = 0.0
        self._last_volume = 0.0
        self._hold_gesture = ""
        self._hold_start = 0.0
        self._hold_fired = False
        self._last_shortcut = 0.0

    def update(self, hand: HandData, gesture: str, now: float | None = None) -> str:
        if self.backend is None:
            return "Input backend unavailable"
        now = time.monotonic() if now is None else now
        if gesture != "Peace Sign":
            self._scroll_ref, self._scroll_acc = None, 0.0
        if gesture != "Rock Sign":
            self._bright_ref, self._bright_acc = None, 0.0
        if gesture != "Open Palm":
            self._swipe.clear()

        action = ""
        if gesture == "Thumbs Up":
            action = self._volume(+1, now)
        elif gesture == "Thumbs Down":
            action = self._volume(-1, now)
        elif gesture == "Peace Sign":
            action = self._scroll(float(hand.norm[8, 1] + hand.norm[12, 1]) / 2)
        elif gesture == "Rock Sign":
            action = self._brightness_step(float(hand.norm[8, 1]), now)
        elif gesture == "Open Palm":
            action = self._slide_swipe(float(hand.norm[0, 0]), now)
        return action or self._shortcut(gesture, now)

    # ---- individual actions ----------------------------------------------------------------
    def _volume(self, direction: int, now: float) -> str:
        if now - self._last_volume < 0.2:
            return ""
        self.backend.press("volumeup" if direction > 0 else "volumedown")
        self._last_volume = now
        return "Volume up" if direction > 0 else "Volume down"

    def _scroll(self, y: float) -> str:
        if self._scroll_ref is None:
            self._scroll_ref = y
            return "Scroll: move hand up/down"
        dy = y - self._scroll_ref
        self._scroll_ref = y
        if abs(dy) > 0.002:
            self._scroll_acc += -dy * self.scroll_gain  # hand up -> scroll up
        clicks = int(self._scroll_acc)
        if clicks:
            self.backend.scroll(clicks)
            self._scroll_acc -= clicks
            return "Scroll up" if clicks > 0 else "Scroll down"
        return "Scroll: move hand up/down"

    def _slide_swipe(self, x: float, now: float) -> str:
        self._swipe.append((now, x))
        while self._swipe and now - self._swipe[0][0] > 0.5:
            self._swipe.popleft()
        dx = self._swipe[-1][1] - self._swipe[0][1]
        if abs(dx) > 0.30 and now - self._last_swipe > 1.2:
            self.backend.press("right" if dx > 0 else "left")
            self._last_swipe = now
            self._swipe.clear()
            return "Next slide" if dx > 0 else "Previous slide"
        return ""

    def _brightness_step(self, y: float, now: float) -> str:
        if self._bright_ref is None:
            self._bright_ref = y
            return "Brightness: move hand up/down"
        self._bright_acc += -(y - self._bright_ref) * self.brightness_gain
        self._bright_ref = y
        if abs(self._bright_acc) < 2 or now - self._last_bright < 0.3:
            return "Brightness: move hand up/down"
        delta, self._bright_acc, self._last_bright = int(self._bright_acc), 0.0, now
        try:
            import screen_brightness_control as sbc
            if self._brightness is None:
                self._brightness = int(sbc.get_brightness(display=0)[0])
            self._brightness = max(0, min(100, self._brightness + delta))
            sbc.set_brightness(self._brightness, display=0)
            self.brightness_supported = True
            return f"Brightness {self._brightness}%"
        except Exception as exc:  # noqa: BLE001 - missing package or unsupported display
            self.brightness_supported = False
            logger.info("Brightness control unavailable: %s", exc)
            return "Brightness unsupported (pip install screen-brightness-control)"

    def _shortcut(self, gesture: str, now: float) -> str:
        if gesture != self._hold_gesture:
            self._hold_gesture, self._hold_start, self._hold_fired = gesture, now, False
        keys = self.shortcuts.get(gesture)
        if not keys or self._hold_fired:
            return ""
        if now - self._hold_start < self.hold_time:
            return f"Hold {gesture} for {'+'.join(keys)}"
        if now - self._last_shortcut < 1.5:
            return ""
        if len(keys) > 1:
            self.backend.hotkey(*keys)
        else:
            self.backend.press(keys[0])
        self._hold_fired, self._last_shortcut = True, now
        return f"Shortcut: {'+'.join(keys)}"
