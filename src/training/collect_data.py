"""Dataset collection: writes labelled, normalised landmarks to a CSV file.

CLI usage (from the project root):
    python -m src.training.collect_data --samples 300
Keys: 1-9,0 choose gesture | SPACE start/stop recording | Q or ESC quit
"""
from __future__ import annotations

import argparse
import csv
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.recognition.features import CSV_HEADER, extract_features
from src.utils import config


class DatasetCollector:
    """Buffers samples in memory and appends them to the CSV on flush()."""

    def __init__(self, csv_path: Path | str = config.DATASET_CSV) -> None:
        self.csv_path = Path(csv_path)
        self._rows: list[list] = []
        self._lock = threading.Lock()

    def add(self, label: str, features: np.ndarray) -> None:
        with self._lock:
            self._rows.append([label] + [f"{v:.6f}" for v in features])

    @property
    def pending(self) -> int:
        return len(self._rows)

    def flush(self) -> int:
        """Append buffered rows to disk; returns how many were written."""
        with self._lock:
            if not self._rows:
                return 0
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            is_new = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                if is_new:
                    writer.writerow(CSV_HEADER)
                writer.writerows(self._rows)
            n = len(self._rows)
            self._rows.clear()
            return n

    @staticmethod
    def counts(csv_path: Path | str = config.DATASET_CSV) -> dict[str, int]:
        """Samples per label currently stored on disk."""
        path = Path(csv_path)
        if not path.exists():
            return {}
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            next(reader, None)
            return dict(Counter(row[0] for row in reader if row))


def run_cli(samples: int = 300, camera_index: int = config.CAMERA_INDEX) -> int:
    import cv2
    from src.detection.camera import Camera
    from src.detection.hand_tracker import HandTracker

    config.ensure_dirs()
    cam = Camera(camera_index, config.FRAME_W, config.FRAME_H)
    if not cam.open():
        print("ERROR: could not open the webcam (is another app using it?).")
        return 1
    tracker = HandTracker(max_hands=1)
    collector = DatasetCollector()
    counts = collector.counts()
    idx, recording, taken, last = 0, False, 0, 0.0
    print(__doc__)
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("ERROR: webcam stopped delivering frames.")
                break
            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame)
            tracker.draw(frame, hands)
            label = config.GESTURES[idx]
            now = time.monotonic()
            if recording and hands and now - last >= 0.04:
                collector.add(label, extract_features(hands[0].lm, hands[0].label))
                taken += 1
                last = now
                if taken >= samples:
                    n = collector.flush()
                    counts = collector.counts()
                    recording = False
                    print(f"Saved {n} samples for '{label}'.")
            status = f"REC {taken}/{samples}" if recording else "SPACE = record"
            lines = [f"[{(idx + 1) % 10}] {label}  (stored: {counts.get(label, 0)})", status,
                     "" if hands else "No hand detected"]
            for k, text in enumerate(l for l in lines if l):
                cv2.putText(frame, text, (10, 28 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 255) if recording else (238, 211, 34), 2, cv2.LINE_AA)
            cv2.imshow("HandVision AI - Dataset Collection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == 32:
                recording = not recording
                taken = 0
                if not recording:
                    collector.flush()
                    counts = collector.counts()
            elif ord("1") <= key <= ord("9"):
                idx, recording = key - ord("1"), False
            elif key == ord("0"):
                idx, recording = 9, False
    finally:
        collector.flush()
        tracker.close()
        cam.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Collect gesture samples with the webcam")
    ap.add_argument("--samples", type=int, default=300, help="samples per recording")
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    args = ap.parse_args()
    raise SystemExit(run_cli(args.samples, args.camera))
