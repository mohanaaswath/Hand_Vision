"""Safe access to PyAutoGUI (returns None where it cannot be used)."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def get_backend():
    try:
        import pyautogui
        pyautogui.PAUSE = 0          # no artificial delay between calls
        pyautogui.FAILSAFE = True    # slam the mouse into a screen corner to abort
        return pyautogui
    except Exception as exc:  # noqa: BLE001 - e.g. no display available
        logger.warning("PyAutoGUI unavailable: %s", exc)
        return None
