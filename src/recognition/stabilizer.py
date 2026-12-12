"""Majority-vote smoothing so the displayed gesture does not flicker."""
from __future__ import annotations

from collections import Counter, deque

from src.utils.config import STABILIZER_WINDOW, UNKNOWN


class GestureStabilizer:
    def __init__(self, window: int = STABILIZER_WINDOW, min_votes: int | None = None) -> None:
        self.window = window
        self.min_votes = min_votes if min_votes is not None else window // 2 + 1
        self._hist: deque[tuple[str, float]] = deque(maxlen=window)
        self.label, self.confidence = UNKNOWN, 0.0

    def update(self, label: str, confidence: float) -> tuple[str, float]:
        self._hist.append((label, confidence))
        top, votes = Counter(l for l, _ in self._hist).most_common(1)[0]
        if votes >= self.min_votes:
            confs = [c for l, c in self._hist if l == top]
            self.label, self.confidence = top, sum(confs) / len(confs)
        return self.label, self.confidence

    def reset(self) -> None:
        self._hist.clear()
        self.label, self.confidence = UNKNOWN, 0.0
