"""Real-time engine: camera -> tracking -> recognition -> controls -> annotated frame.

Runs in a background thread; the GUI polls get_frame() / get_state().
"""
from __future__ import annotations

import logging
import threading
import time
from enum import Enum

import cv2
import numpy as np

from src.controls.drawing import VirtualCanvas
from src.controls.mouse import VirtualMouse
from src.controls.system import SystemController
from src.detection.camera import Camera
from src.detection.hand_tracker import HandTracker
from src.recognition.classifier import GestureClassifier
from src.recognition.features import extract_features
from src.recognition.rules import classify_rules
from src.recognition.stabilizer import GestureStabilizer
from src.training.collect_data import DatasetCollector
from src.utils import config
from src.utils.helpers import FPSCounter

logger = logging.getLogger(__name__)
_CYAN, _PURPLE = (238, 211, 34), (246, 92, 139)


class Mode(str, Enum):
    IDLE = "Tracking Only"
    MOUSE = "Virtual Mouse"
    DRAW = "Virtual Drawing"
    SYSTEM = "System Control"


class HandVisionEngine:
    def __init__(self, on_message=None) -> None:
        config.ensure_dirs()
        self._on_message = on_message or (lambda msg: logger.info(msg))
        self.classifier = GestureClassifier()
        self.classifier.load()
        self.mouse = VirtualMouse()
        self.canvas = VirtualCanvas(config.FRAME_W, config.FRAME_H)
        self.system = SystemController(backend=self.mouse.backend)
        self.collector = DatasetCollector()
        self.mode = Mode.IDLE
        self.control_hand = "Any"        # "Any" | "Right" | "Left"
        self.recognizer = "Auto"         # "Auto" | "Rules" | "Model"

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame_rgb: np.ndarray | None = None
        self._last_bgr: np.ndarray | None = None
        self._stabilizers: dict[str, GestureStabilizer] = {}
        self._collect: dict | None = None
        self._action, self._action_t = "", 0.0
        self._state = self._blank_state()

    # ---- public API ---------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="HandVisionEngine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def set_mode(self, mode: Mode) -> None:
        self.mode = mode
        self._reset_controls()
        self._msg(f"Mode: {mode.value}")

    def reload_model(self) -> bool:
        ok = self.classifier.load()
        self._msg("Gesture model loaded" if ok else "No valid gesture model found")
        return ok

    def get_frame(self) -> np.ndarray | None:
        return self._frame_rgb

    def clear_error(self) -> None:
        with self._lock:
            self._state["error"] = None

    def get_state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def start_collection(self, label: str, target: int) -> bool:
        label = label.strip()
        if not self.running:
            self._msg("Start tracking before collecting data")
            return False
        if not label or target <= 0:
            self._msg("Enter a gesture name and a positive sample count")
            return False
        self._collect = {"label": label, "target": int(target), "count": 0, "last": 0.0}
        self._msg(f"Recording '{label}' - hold the gesture in front of the camera")
        return True

    def stop_collection(self) -> None:
        c, self._collect = self._collect, None
        if c is not None:
            n = self.collector.flush()
            self._msg(f"Saved {n} samples for '{c['label']}' to {config.DATASET_CSV.name}")

    def save_snapshot(self):
        if self._last_bgr is None:
            return None
        config.SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        path = config.SCREENSHOTS_DIR / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
        ok, buf = cv2.imencode(".png", self._last_bgr)
        if not ok:
            return None
        buf.tofile(str(path))
        return path

    # ---- internals --------------------------------------------------------------------------
    @staticmethod
    def _blank_state() -> dict:
        return {"running": False, "error": None, "fps": 0.0, "mode": Mode.IDLE.value, "hands": [],
                "gesture": "-", "confidence": None, "source": "-", "action": "", "collect": None,
                "model_loaded": False}

    def _msg(self, text: str) -> None:
        try:
            self._on_message(text)
        except Exception:  # noqa: BLE001 - never let UI callbacks kill the loop
            logger.exception("message callback failed")

    def _fail(self, text: str) -> None:
        logger.error(text)
        with self._lock:
            self._state.update(running=False, error=text)
        self._msg("ERROR: " + text)

    def _reset_controls(self) -> None:
        self.mouse.reset()
        self.canvas.reset_stroke()
        self.system.reset()

    def _run(self) -> None:
        cam = Camera(config.CAMERA_INDEX, config.FRAME_W, config.FRAME_H)
        if not cam.open():
            self._fail("Could not open the webcam. Make sure it is connected, not in use by another "
                       "app, and allowed under Windows Settings > Privacy > Camera.")
            return
        try:
            tracker = HandTracker()
        except Exception as exc:  # noqa: BLE001
            cam.release()
            self._fail(f"Could not initialise MediaPipe: {exc}")
            return

        fps, failures = FPSCounter(), 0
        with self._lock:
            self._state.update(running=True, error=None)
        self._msg("Tracking started")
        try:
            while not self._stop.is_set():
                ok, frame = cam.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 30:
                        self._fail("Lost connection to the webcam.")
                        break
                    time.sleep(0.03)
                    continue
                failures = 0
                self._process(cv2.flip(frame, 1), tracker, fps.tick())
        except Exception as exc:  # noqa: BLE001
            logger.exception("Processing loop crashed")
            self._fail(f"Unexpected error: {exc}")
        finally:
            tracker.close()
            cam.release()
            self.stop_collection()
            self._reset_controls()
            self._frame_rgb = None
            with self._lock:
                self._state.update(running=False, fps=0.0, hands=[], gesture="-", confidence=None, action="")
            self._msg("Tracking stopped")

    def _recognize(self, hand) -> tuple[str, float, str]:
        """Return (gesture, confidence, source)."""
        want_model = self.recognizer in ("Auto", "Model")
        if want_model and self.classifier.loaded:
            label, conf = self.classifier.predict(extract_features(hand.lm, hand.label))
            return label, conf, "ML model"
        if self.recognizer == "Model":
            return config.UNKNOWN, 0.0, "ML model (not trained)"
        return classify_rules(hand.lm), 1.0, "Rules"

    def _pick_control_hand(self, results):
        pool = [r for r in results if self.control_hand == "Any" or r[0].label == self.control_hand]
        return max(pool, key=lambda r: r[0].score) if pool else None

    def _process(self, frame: np.ndarray, tracker: HandTracker, fps: float) -> None:
        now = time.monotonic()
        h, w = frame.shape[:2]
        if self.canvas.size != (w, h):
            self.canvas.resize(w, h)

        hands = tracker.process(frame)
        results, src = [], "-"
        for hand in hands:
            g, c, src = self._recognize(hand)
            g, c = self._stabilizers.setdefault(hand.label, GestureStabilizer()).update(g, c)
            results.append((hand, g, c))
        for lbl in [l for l in self._stabilizers if l not in {r[0].label for r in results}]:
            del self._stabilizers[lbl]

        ctrl = self._pick_control_hand(results)
        action = ""
        if self._collect is not None:
            self._collect_step(ctrl, now)
        elif ctrl is None:
            self._reset_controls()
        else:
            hand, g, _ = ctrl
            try:
                if self.mode is Mode.MOUSE:
                    action = self.mouse.update(hand, now)
                elif self.mode is Mode.DRAW:
                    action = self.canvas.update(hand, g, now)
                elif self.mode is Mode.SYSTEM:
                    action = self.system.update(hand, g, now)
            except Exception as exc:  # noqa: BLE001
                self._control_error(exc)

        if action:
            self._action, self._action_t = action, now
        shown_action = self._action if now - self._action_t < 1.2 else ""

        # ---- render ----
        if self.mode is Mode.DRAW:
            self.canvas.overlay(frame)
        if self.mode is Mode.MOUSE:
            m = self.mouse.frame_margin
            cv2.rectangle(frame, (int(w * m), int(h * m)), (int(w * (1 - m)), int(h * (1 - m))), _PURPLE, 1)
        captions = [f"{hd.label} {hd.score:.0%} | {g}" + (f" {c:.0%}" if src.startswith("ML") else "")
                    for hd, g, c in results]
        tracker.draw(frame, hands, captions)
        self._draw_hud(frame, fps, shown_action)
        self._last_bgr = frame.copy()
        self._frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        primary = ctrl or (results[0] if results else None)
        with self._lock:
            self._state.update(
                fps=fps, mode=self.mode.value, source=src if hands else "-", action=shown_action,
                hands=[{"label": hd.label, "score": hd.score, "gesture": g, "conf": c} for hd, g, c in results],
                gesture=primary[1] if primary else "-",
                confidence=(primary[2] if primary and src.startswith("ML") else None),
                model_loaded=self.classifier.loaded,
                collect=dict(self._collect) if self._collect else None)

    def _control_error(self, exc: Exception) -> None:
        if "FailSafe" in type(exc).__name__:
            self._msg("PyAutoGUI fail-safe triggered (mouse hit a screen corner). Control disabled.")
        else:
            logger.exception("Control error")
            self._msg(f"Control error: {exc}. Control disabled.")
        self.mode = Mode.IDLE
        self._reset_controls()

    def _collect_step(self, ctrl, now: float) -> None:
        c = self._collect
        if c is None or ctrl is None or now - c["last"] < 0.05:
            return
        hand = ctrl[0]
        self.collector.add(c["label"], extract_features(hand.lm, hand.label))
        c["count"] += 1
        c["last"] = now
        if c["count"] >= c["target"]:
            self.stop_collection()

    def _draw_hud(self, frame: np.ndarray, fps: float, action: str) -> None:
        lines = [f"FPS {fps:4.0f}", f"Mode: {self.mode.value}"]
        if action:
            lines.append(action)
        if self._collect:
            lines.append(f"REC {self._collect['label']} {self._collect['count']}/{self._collect['target']}")
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (260, 12 + 24 * len(lines)), (26, 15, 11), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        _CYAN if i != 2 else (255, 255, 255), 1, cv2.LINE_AA)
