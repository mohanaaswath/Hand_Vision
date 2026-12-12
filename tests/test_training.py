import numpy as np

from src.recognition.classifier import GestureClassifier
from src.recognition.features import extract_features
from src.training.collect_data import DatasetCollector
from src.training.train_model import train
from tests.conftest import GESTURE_HANDS, make_hand


def _build_csv(path, per_class=60, seed=0):
    rng = np.random.default_rng(seed)
    col = DatasetCollector(path)
    for name in ("Open Palm", "Closed Fist", "Peace Sign", "Pointing Finger", "Thumbs Up"):
        for _ in range(per_class):
            lm = make_hand(**GESTURE_HANDS[name])
            lm = lm * rng.uniform(0.8, 1.3) + rng.uniform(-.1, .1, 3).astype(np.float32) * [1, 1, 0]
            lm += rng.normal(0, 0.006, lm.shape).astype(np.float32)
            col.add(name, extract_features(lm))
    assert col.flush() == 5 * per_class


def test_train_save_load_predict(tmp_path):
    csv_path, model = tmp_path / "g.csv", tmp_path / "m.joblib"
    _build_csv(csv_path)
    assert DatasetCollector.counts(csv_path)["Open Palm"] == 60
    m = train(csv_path, model, tmp_path / "cm.png", tmp_path / "r.txt", n_estimators=50, progress=lambda s: None)
    assert m["accuracy"] > 0.9 and m["f1"] > 0.9
    assert (tmp_path / "cm.png").stat().st_size > 0 and (tmp_path / "r.txt").exists()

    clf = GestureClassifier(model)
    assert clf.load()
    label, conf = clf.predict(extract_features(make_hand(**GESTURE_HANDS["Peace Sign"])))
    assert label == "Peace Sign" and conf > 0.65
    clf.threshold = 1.01  # impossible to reach -> must reject instead of guessing
    assert clf.predict(extract_features(make_hand(**GESTURE_HANDS["Peace Sign"])))[0] == "Unknown"


def test_train_requires_enough_data(tmp_path):
    col = DatasetCollector(tmp_path / "tiny.csv")
    for _ in range(3):
        col.add("A", np.zeros(63))
        col.add("B", np.ones(63))
    col.flush()
    try:
        train(tmp_path / "tiny.csv", tmp_path / "m.joblib", tmp_path / "c.png", tmp_path / "r.txt",
              progress=lambda s: None)
        assert False, "should have raised"
    except ValueError as exc:
        assert "at least 10" in str(exc)


def test_missing_model_is_handled(tmp_path):
    assert GestureClassifier(tmp_path / "nope.joblib").load() is False
