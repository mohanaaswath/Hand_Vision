"""Landmark normalisation shared by data collection, training and inference."""
from __future__ import annotations

import numpy as np

from src.utils.config import NUM_FEATURES

FEATURE_NAMES = [f"{axis}{i}" for i in range(21) for axis in "xyz"]
CSV_HEADER = ["label"] + FEATURE_NAMES


def extract_features(lm: np.ndarray, handedness: str = "Right") -> np.ndarray:
    """Convert (21, 3) landmarks into a translation/scale invariant 63-vector.

    1. Left hands are mirrored so both hands share one canonical orientation.
    2. The wrist (landmark 0) becomes the origin.
    3. Everything is divided by the largest wrist-to-landmark distance.
    Rotation is intentionally kept so Thumbs Up and Thumbs Down stay distinct.
    """
    pts = np.asarray(lm, dtype=np.float32).copy()
    if pts.shape != (21, 3):
        raise ValueError(f"Expected (21, 3) landmarks, got {pts.shape}")
    if handedness == "Left":
        pts[:, 0] *= -1.0
    pts -= pts[0]
    scale = float(np.max(np.linalg.norm(pts[:, :2], axis=1)))
    if scale < 1e-6:
        scale = 1.0
    pts /= scale
    feats = pts.flatten()
    assert feats.size == NUM_FEATURES
    return feats
