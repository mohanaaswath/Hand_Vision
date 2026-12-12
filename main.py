"""HandVision AI entry point.

    python main.py              launch the desktop dashboard
    python main.py --collect    collect gesture samples (OpenCV window)
    python main.py --train      train + evaluate the Random Forest model
    python main.py --predict    real-time prediction window
"""
from __future__ import annotations

import argparse
import sys

from src.utils import config
from src.utils.helpers import setup_logging


def main() -> int:
    ap = argparse.ArgumentParser(description="HandVision AI")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--collect", action="store_true", help="collect gesture dataset with the webcam")
    g.add_argument("--train", action="store_true", help="train the gesture classifier")
    g.add_argument("--predict", action="store_true", help="real-time gesture prediction window")
    ap.add_argument("--samples", type=int, default=300, help="samples per recording (with --collect)")
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="webcam index")
    args = ap.parse_args()

    setup_logging()
    config.ensure_dirs()
    config.CAMERA_INDEX = args.camera

    if args.collect:
        from src.training.collect_data import run_cli
        return run_cli(args.samples, args.camera)
    if args.train:
        from src.training.train_model import train
        try:
            train()
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}")
            return 1
        return 0
    if args.predict:
        from src.recognition.realtime_predict import run
        return run(args.camera)

    try:
        from src.interface.app import run
    except ImportError as exc:
        print(f"Missing dependency: {exc}\nRun: pip install -r requirements.txt")
        return 1
    run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
