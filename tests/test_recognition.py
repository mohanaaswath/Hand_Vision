import numpy as np
import pytest

from src.recognition.features import extract_features
from src.recognition.rules import classify_rules
from src.recognition.stabilizer import GestureStabilizer
from tests.conftest import GESTURE_HANDS, make_hand


@pytest.mark.parametrize("name,spec", GESTURE_HANDS.items())
def test_rules_recognise_every_gesture(name, spec):
    assert classify_rules(make_hand(**spec)) == name


def test_features_shape_and_invariance():
    lm = make_hand(index=True)
    f = extract_features(lm)
    assert f.shape == (63,)
    moved = lm * 2.0 + np.array([0.3, -0.1, 0], dtype=np.float32)  # scale + translate
    assert np.allclose(f, extract_features(moved), atol=1e-5)


def test_left_hand_is_mirrored_to_right():
    lm = make_hand(index=True, middle=True)
    mirrored = lm.copy()
    mirrored[:, 0] = 1.0 - mirrored[:, 0]  # a real left hand looks like a mirrored right hand
    assert np.allclose(extract_features(lm, "Right"), extract_features(mirrored, "Left"), atol=1e-5)


def test_features_reject_bad_shape():
    with pytest.raises(ValueError):
        extract_features(np.zeros((10, 3)))


def test_stabilizer_ignores_single_frame_glitch():
    s = GestureStabilizer(window=7)
    for _ in range(6):
        s.update("Open Palm", 0.9)
    assert s.update("Closed Fist", 0.9)[0] == "Open Palm"
