"""MediaPipe hand tracking: 21 landmarks, handedness, multi-hand, drawing."""
from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from src.detection.hand_data import HandData
from src.utils import config

_PURPLE_BGR = (246, 92, 139)
_CYAN_BGR = (238, 211, 34)


class HandTracker:
    """Thin wrapper around mediapipe.solutions.hands.

    NOTE: frames must be mirrored (cv2.flip(frame, 1)) *before* calling
    process(); MediaPipe then reports the user's real left/right hand.
    """

    def __init__(self, max_hands=config.MAX_HANDS, detection_conf=config.DETECTION_CONF,
                 tracking_conf=config.TRACKING_CONF, complexity=config.MODEL_COMPLEXITY) -> None:
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=complexity,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self._lm_style = self._mp_draw.DrawingSpec(color=_PURPLE_BGR, thickness=-1, circle_radius=3)
        self._conn_style = self._mp_draw.DrawingSpec(color=_CYAN_BGR, thickness=2)

    def process(self, frame_bgr: np.ndarray) -> list[HandData]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False  # lets MediaPipe avoid a copy
        result = self._hands.process(rgb)
        hands: list[HandData] = []
        if not result.multi_hand_landmarks:
            return hands
        aspect = w / h
        for lms, handed in zip(result.multi_hand_landmarks, result.multi_handedness):
            cls = handed.classification[0]
            norm = np.array([[p.x, p.y, p.z] for p in lms.landmark], dtype=np.float32)
            lm = norm.copy()
            lm[:, 0] *= aspect  # undo the 4:3 stretch so geometry is isotropic
            lm[:, 2] *= aspect
            hands.append(HandData(cls.label, float(cls.score), norm, lm, lms))
        return hands

    def draw(self, frame: np.ndarray, hands: list[HandData], captions: list[str] | None = None) -> None:
        """Draw skeleton, bounding box and caption for every hand."""
        h, w = frame.shape[:2]
        for i, hand in enumerate(hands):
            self._mp_draw.draw_landmarks(frame, hand.raw, self._mp_hands.HAND_CONNECTIONS,
                                         self._lm_style, self._conn_style)
            xs, ys = hand.norm[:, 0] * w, hand.norm[:, 1] * h
            x1, y1 = int(xs.min()) - 14, int(ys.min()) - 14
            x2, y2 = int(xs.max()) + 14, int(ys.max()) + 14
            cv2.rectangle(frame, (x1, y1), (x2, y2), _CYAN_BGR, 1)
            text = captions[i] if captions else f"{hand.label} {hand.score:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(y1, th + 8)
            cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 8, ty), _PURPLE_BGR, -1)
            cv2.putText(frame, text, (x1 + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)

    def close(self) -> None:
        self._hands.close()
