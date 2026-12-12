"""Geometric (rule-based) finger analysis and gesture fallback."""
from __future__ import annotations

import numpy as np

from src.utils.config import UNKNOWN
from src.utils.helpers import distance

TIPS = (4, 8, 12, 16, 20)
PIPS = (3, 6, 10, 14, 18)  # for the thumb this is the IP joint


def hand_size(lm: np.ndarray) -> float:
    """Palm length (wrist -> middle-finger MCP); used to normalise distances."""
    return max(distance(lm[0], lm[9]), 1e-6)


def finger_states(lm: np.ndarray) -> tuple[bool, bool, bool, bool, bool]:
    """Return (thumb, index, middle, ring, pinky) extended flags.

    Orientation independent: a finger is extended when its tip is farther from
    the wrist than its PIP joint. The thumb is compared against the pinky base.
    """
    wrist = lm[0]
    fingers = []
    thumb_ext = distance(lm[4], lm[17]) > 1.1 * distance(lm[3], lm[17])
    fingers.append(thumb_ext)
    for tip, pip in zip(TIPS[1:], PIPS[1:]):
        fingers.append(distance(lm[tip], wrist) > 1.1 * distance(lm[pip], wrist))
    return tuple(bool(f) for f in fingers)  # type: ignore[return-value]


def pinch_ratio(lm: np.ndarray) -> float:
    """Thumb-tip to index-tip distance relative to palm size (0 = touching)."""
    return distance(lm[4], lm[8]) / hand_size(lm)


def classify_rules(lm: np.ndarray) -> str:
    """Classify the 10 supported gestures from landmark geometry only."""
    t, i, m, r, p = finger_states(lm)
    others = (i, m, r, p)

    if pinch_ratio(lm) < 0.35 and m and r and p:
        return "OK Sign"
    if not any(others):
        if t:  # thumb out with a closed hand: up or down?
            dx, dy = lm[4, 0] - lm[2, 0], lm[4, 1] - lm[2, 1]
            length = float(np.hypot(dx, dy))
            if length > 0 and abs(dy) > 0.6 * length:
                return "Thumbs Up" if dy < 0 else "Thumbs Down"
            return UNKNOWN
        return "Closed Fist"
    if all(others):
        return "Open Palm" if t else "Four Fingers"
    if i and p and not m and not r:
        return "Rock Sign"
    if i and m and r and not p:
        return "Three Fingers"
    if i and m and not r and not p:
        return "Peace Sign"
    if i and not (m or r or p):
        return "Pointing Finger"
    return UNKNOWN
