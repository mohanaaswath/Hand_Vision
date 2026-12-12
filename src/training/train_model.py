"""Train, evaluate and save the Random Forest gesture classifier.

CLI usage:  python -m src.training.train_model
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import cross_val_score, train_test_split

from src.utils import config


def load_dataset(csv_path: Path | str = config.DATASET_CSV) -> tuple[np.ndarray, np.ndarray]:
    """Read the CSV into (X, y). Malformed rows are skipped."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Collect samples first.")
    X, y = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for row in reader:
            if len(row) != config.NUM_FEATURES + 1:
                continue
            try:
                X.append([float(v) for v in row[1:]])
                y.append(row[0])
            except ValueError:
                continue
    return np.asarray(X, dtype=np.float32), np.asarray(y)


def _save_confusion_matrix(cm: np.ndarray, classes: list[str], out: Path, accuracy: float) -> None:
    import matplotlib
    matplotlib.use("Agg")  # no GUI backend: safe to call from a worker thread
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 7.5), facecolor=config.BG)
    ax.set_facecolor(config.BG)
    im = ax.imshow(cm, cmap="cool")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", color=config.TEXT)
    ax.set_yticks(range(len(classes)), classes, color=config.TEXT)
    ax.set_xlabel("Predicted", color=config.CYAN)
    ax.set_ylabel("Actual", color=config.CYAN)
    ax.set_title(f"Gesture Confusion Matrix (test accuracy {accuracy:.1%})", color=config.TEXT)
    thresh = cm.max() / 2 if cm.max() else 1
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                    color="black" if cm[r, c] > thresh else "white")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=config.BG)
    plt.close(fig)


def train(csv_path: Path | str = config.DATASET_CSV, model_path: Path | str = config.MODEL_PATH,
          confusion_png: Path | str = config.CONFUSION_MATRIX_PNG,
          report_txt: Path | str = config.REPORT_TXT, test_size: float = 0.2,
          n_estimators: int = 200, progress: Callable[[str], None] = print) -> dict:
    """Full pipeline: load -> split -> fit -> evaluate -> save. Returns metrics."""
    X, y = load_dataset(csv_path)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Need at least 2 different gestures to train (collect more classes).")
    if counts.min() < 10:
        weak = ", ".join(f"{c} ({n})" for c, n in zip(classes, counts) if n < 10)
        raise ValueError(f"Need at least 10 samples per gesture. Too few: {weak}")
    progress(f"Loaded {len(y)} samples, {len(classes)} gestures")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
    progress(f"Training Random Forest ({n_estimators} trees) on {len(y_tr)} samples...")
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1,
                                 class_weight="balanced")
    clf.fit(X_tr, y_tr)

    pred = clf.predict(X_te)
    acc = float(accuracy_score(y_te, pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
    report = classification_report(y_te, pred, zero_division=0)
    cm = confusion_matrix(y_te, pred, labels=clf.classes_)

    cv_mean = None
    folds = min(5, int(counts.min()))
    if folds >= 2:
        progress(f"Running {folds}-fold cross-validation...")
        cv_mean = float(cross_val_score(
            RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced"),
            X, y, cv=folds).mean())

    clf.n_jobs = 1  # single-sample inference is much faster without thread overhead
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = {"accuracy": acc, "precision": float(prec), "recall": float(rec), "f1": float(f1),
               "cv_accuracy": cv_mean, "n_samples": int(len(y)), "classes": [str(c) for c in clf.classes_],
               "report": report, "model_path": str(model_path), "confusion_png": str(confusion_png)}
    joblib.dump({"model": clf, "n_features": config.NUM_FEATURES, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "metrics": {k: v for k, v in metrics.items() if k not in ("report",)}}, model_path)

    Path(report_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(report_txt).write_text(report, encoding="utf-8")
    _save_confusion_matrix(cm, [str(c) for c in clf.classes_], Path(confusion_png), acc)

    progress(f"Accuracy {acc:.2%} | macro precision {prec:.2%} | recall {rec:.2%} | F1 {f1:.2%}")
    progress("\n" + report)
    progress(f"Model saved to {model_path}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the HandVision AI gesture classifier")
    ap.add_argument("--csv", default=str(config.DATASET_CSV))
    ap.add_argument("--trees", type=int, default=200)
    args = ap.parse_args()
    config.ensure_dirs()
    try:
        train(args.csv, n_estimators=args.trees)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1)
