"""Stand-alone real-time prediction window (no GUI, no computer control).

Usage:  python -m src.recognition.realtime_predict
"""
from __future__ import annotations

import cv2

from src.detection.camera import Camera
from src.detection.hand_tracker import HandTracker
from src.recognition.classifier import GestureClassifier
from src.recognition.features import extract_features
from src.recognition.rules import classify_rules
from src.recognition.stabilizer import GestureStabilizer
from src.utils import config
from src.utils.helpers import FPSCounter


def run(camera_index: int = config.CAMERA_INDEX) -> int:
    clf = GestureClassifier()
    use_model = clf.load()
    if not use_model:
        print("No trained model found - using rule-based recognition. "
              "Collect data and train for custom gestures.")
    cam = Camera(camera_index, config.FRAME_W, config.FRAME_H)
    if not cam.open():
        print("ERROR: could not open the webcam.")
        return 1
    tracker, fps, stabs = HandTracker(), FPSCounter(), {}
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("ERROR: webcam stopped delivering frames.")
                break
            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame)
            captions = []
            for hand in hands:
                if use_model:
                    g, c = clf.predict(extract_features(hand.lm, hand.label))
                else:
                    g, c = classify_rules(hand.lm), 1.0
                g, c = stabs.setdefault(hand.label, GestureStabilizer()).update(g, c)
                captions.append(f"{hand.label} {hand.score:.0%} | {g}" + (f" {c:.0%}" if use_model else ""))
            tracker.draw(frame, hands, captions)
            cv2.putText(frame, f"FPS {fps.tick():.0f}  (Q to quit)", (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (238, 211, 34), 2, cv2.LINE_AA)
            cv2.imshow("HandVision AI - Real-time Prediction", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        tracker.close()
        cam.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
