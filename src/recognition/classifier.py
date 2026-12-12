"""Loads the trained Random Forest and predicts gestures with a reject option."""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np

from src.utils import config

logger = logging.getLogger(__name__)


class GestureClassifier:
    def __init__(self, model_path: Path | str = config.MODEL_PATH,
                 threshold: float = config.CONFIDENCE_THRESHOLD) -> None:
        self.model_path = Path(model_path)
        self.threshold = threshold
        self._model = None
        self.classes: list[str] = []

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> bool:
        """Load the model from disk. Returns False (never raises) on failure."""
        self._model, self.classes = None, []
        if not self.model_path.exists():
            logger.info("No trained model at %s", self.model_path)
            return False
        try:
            bundle = joblib.load(self.model_path)
            model = bundle["model"]
            if bundle.get("n_features", config.NUM_FEATURES) != config.NUM_FEATURES:
                raise ValueError("model was trained with a different feature size")
            self._model = model
            self.classes = [str(c) for c in model.classes_]
            logger.info("Loaded gesture model (%d classes)", len(self.classes))
            return True
        except Exception as exc:  # noqa: BLE001 - corrupted/incompatible file
            logger.error("Could not load model: %s", exc)
            self._model = None
            return False

    def predict(self, features: np.ndarray) -> tuple[str, float]:
        """Return (label, confidence). Low confidence -> ("Unknown", conf)."""
        if self._model is None:
            return config.UNKNOWN, 0.0
        proba = self._model.predict_proba(features.reshape(1, -1))[0]
        idx = int(np.argmax(proba))
        conf = float(proba[idx])
        label = str(self._model.classes_[idx])
        if conf < self.threshold:
            return config.UNKNOWN, conf
        return label, conf
