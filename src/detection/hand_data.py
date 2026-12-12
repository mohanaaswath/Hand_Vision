"""Lightweight container for one detected hand (no heavy imports)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class HandData:
    label: str            # "Left" or "Right" (as the user sees their own hands)
    score: float          # handedness / tracking confidence 0..1
    norm: np.ndarray      # (21, 3) MediaPipe normalised coordinates (0..1)
    lm: np.ndarray        # (21, 3) aspect-ratio corrected copy used for geometry/features
    raw: Any = None       # original MediaPipe landmark list (for drawing)
