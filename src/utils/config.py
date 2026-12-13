"""Central configuration for HandVision AI."""
from __future__ import annotations

import sys
from pathlib import Path

# In a PyInstaller build, keep generated data beside the executable so the
# app can read and write it without relying on PyInstaller's temporary folder.
ROOT_DIR = (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parents[2])
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
DRAWINGS_DIR = ROOT_DIR / "drawings"
SCREENSHOTS_DIR = ROOT_DIR / "screenshots"

DATASET_CSV = DATASET_DIR / "gestures.csv"
MODEL_PATH = MODELS_DIR / "gesture_rf.joblib"
CONFUSION_MATRIX_PNG = MODELS_DIR / "confusion_matrix.png"
REPORT_TXT = MODELS_DIR / "classification_report.txt"
SHORTCUTS_FILE = ROOT_DIR / "shortcuts.json"  # optional user overrides

# The ten built-in gestures. Control logic refers to these exact names.
GESTURES = [
    "Open Palm", "Closed Fist", "Thumbs Up", "Thumbs Down", "Peace Sign",
    "OK Sign", "Pointing Finger", "Three Fingers", "Four Fingers", "Rock Sign",
]
UNKNOWN = "Unknown"

# Camera / tracking
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 640, 480
MAX_HANDS = 2
DETECTION_CONF = 0.7
TRACKING_CONF = 0.6
MODEL_COMPLEXITY = 0          # 0 = fastest MediaPipe hand model

# Recognition
NUM_FEATURES = 63             # 21 landmarks * (x, y, z)
CONFIDENCE_THRESHOLD = 0.65   # below this the gesture is reported as Unknown
STABILIZER_WINDOW = 7

# Dark dashboard palette
BG = "#0B0F1A"
PANEL = "#131A2B"
PANEL_ALT = "#1B2540"
PURPLE = "#8B5CF6"
BLUE = "#3B82F6"
CYAN = "#22D3EE"
TEXT = "#E5E7EB"
MUTED = "#94A3B8"


def ensure_dirs() -> None:
    """Create the data folders if they do not exist yet."""
    for folder in (DATASET_DIR, MODELS_DIR, DRAWINGS_DIR, SCREENSHOTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
