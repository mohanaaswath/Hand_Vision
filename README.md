# HandVision AI

Real-time hand tracking and gesture recognition with a custom-trained Random Forest model,
plus a virtual mouse, air drawing, and safe computer control - all from a webcam, in a dark CustomTkinter dashboard.

**Stack:** Python 3.11 - OpenCV - MediaPipe (21 landmarks) - NumPy - scikit-learn (Random Forest) - PyAutoGUI - Joblib - Matplotlib - CustomTkinter

## Project structure

```
HandVision-AI/
├── dataset/            gestures.csv is created here by data collection
├── models/             gesture_rf.joblib, confusion_matrix.png, classification_report.txt
├── screenshots/        snapshots from the dashboard
├── drawings/           saved PNG drawings
├── src/
│   ├── detection/      camera.py, hand_tracker.py (MediaPipe), hand_data.py
│   ├── recognition/    features.py, rules.py, classifier.py, stabilizer.py, realtime_predict.py
│   ├── controls/       mouse.py, drawing.py, system.py, input_backend.py
│   ├── interface/      app.py (CustomTkinter dashboard)
│   ├── training/       collect_data.py, train_model.py
│   ├── utils/          config.py, helpers.py
│   └── engine.py       background loop tying everything together
├── tests/              pytest suite (no webcam needed)
├── main.py   requirements.txt   README.md   .gitignore
```

## Installation (Windows 10 / 11)

Use **Python 3.11 (64-bit)**. In PowerShell, from the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process Bypass`.
Allow camera access under **Settings > Privacy & security > Camera** (including "Let desktop apps access your camera").

Optional brightness control: `pip install screen-brightness-control`

## Running

```powershell
python main.py              # desktop dashboard
python main.py --collect    # dataset collection window
python main.py --train      # train + evaluate the model
python main.py --predict    # stand-alone real-time prediction window
```
Add `--camera 1` to use a different webcam.

## Building a Windows app

On a Windows build machine, install the project requirements and PyInstaller:

```powershell
python -m pip install -r requirements.txt pyinstaller
python -m PyInstaller --noconfirm HandVisionAI.spec
```

Distribute the complete `dist\HandVisionAI` folder (not just the `.exe`). Run
`dist\HandVisionAI\HandVisionAI.exe` from a user-writable folder. The app
creates `dataset`, `models`, `drawings`, and `screenshots` beside the executable;
copy a trained `models\gesture_rf.joblib` there if you want to ship a model.
The target computer needs webcam permission. Build on Windows for Windows, and
test the output on a clean Windows machine before distributing it.

## Workflow: collect data -> train -> use

Without a model the app falls back to **rule-based** recognition so it works immediately. For the custom ML pipeline:

**1. Collect samples** - either in the dashboard (*Dataset* tab: pick a gesture, set the sample count, *Start recording*)
or with `python main.py --collect` (keys `1-9,0` choose a gesture, `SPACE` starts/stops recording, `Q` quits).
- Record **200-400 samples per gesture**, moving and rotating the hand slightly, at different distances.
- Record with **both hands** and in different lighting. Samples are normalised (wrist-origin, scale-invariant, left hand mirrored), so one dataset serves both hands.
- Each gesture needs at least 10 samples and you need at least 2 gestures. You can also type your own gesture names (the built-in controls only react to the ten built-in names).

**2. Train** - *Model* tab > *Train model*, or `python main.py --train`.
Reports accuracy, macro precision / recall / F1, cross-validation accuracy and the full classification report,
and saves `models/gesture_rf.joblib`, `models/confusion_matrix.png`, `models/classification_report.txt`.

**3. Use** - the dashboard loads the model automatically (*Reload model* after retraining elsewhere).
Predictions below the confidence threshold (default 0.65, slider in the *Control* tab) are shown as **Unknown** instead of a wrong guess.
A majority vote over the last 7 frames removes flicker. *Recognizer*: `Auto` (model if present, else rules), `Rules`, or `Model`.

## Modes (mutually exclusive, all off by default)

| Mode | What it does |
|---|---|
| **Mouse control** | Index fingertip moves the cursor inside the purple box on the preview (smoothed, kept 5 px away from screen edges). **Pinch** thumb + index = left click (once per pinch, 0.5 s cooldown; cursor freezes while pinching). A **closed fist pauses** the mouse and never clicks, so keep another finger extended when you pinch. |
| **Drawing mode** | Pointing finger = draw - Peace = pen up - Three fingers = erase - Rock = next colour - Four fingers = next brush size - Open palm held 1.5 s = clear. Colour, thickness, clear and *Save drawing as PNG* are also in the *Draw* tab. |
| **System control** | Enabling it asks for confirmation. Thumbs up/down = volume - Peace + move hand up/down = scroll - Rock + move up/down = brightness (optional package) - Open-palm swipe left/right = previous/next slide - OK sign (hold 0.8 s) = play/pause - Three fingers (hold 0.8 s) = F5 (start slideshow). |

**Safety:** no system action happens until you switch a mode on; switching it off or stopping tracking stops all actions.
PyAutoGUI's fail-safe is on (slam the mouse into a screen corner to abort) and the app drops back to tracking-only if it triggers.
Keyboard shortcuts can be customised in an optional `shortcuts.json` in the project root, e.g. `{"OK Sign": ["ctrl", "s"]}`;
unknown keys and dangerous combos (Alt+F4, Ctrl+Alt+Del, Win+L, Ctrl+Shift+Esc) are rejected.

## Tests

```powershell
pytest
```
Covers feature normalisation, all 10 rule-based gestures, the full train/save/load/predict pipeline (including Unknown rejection),
mouse clicking/cooldown/boundaries, the canvas and the system controller, using synthetic landmarks and a fake input backend.
**Manual checks:** run `python main.py --predict`, then the dashboard: unplug/cover the camera (should show a clear error, not crash), and try each mode.

## Tuning and troubleshooting

- **Low FPS:** close other camera apps, improve lighting; the lightest MediaPipe model is already used (`MODEL_COMPLEXITY = 0` in `src/utils/config.py`).
- **Jittery or sluggish cursor:** adjust `PointSmoother` values in `src/utils/helpers.py` and `frame_margin` in `VirtualMouse`.
- **Clicks too easy/hard:** tune `pinch_on` / `pinch_off` in `src/controls/mouse.py`.
- **"Could not open the webcam":** another app is using it, wrong `--camera` index, or camera privacy settings.
- **`module 'mediapipe' has no attribute 'solutions'`:** you installed a newer mediapipe; run `pip install mediapipe==0.10.21`.
- **Many Unknown predictions:** collect more varied samples or lower the threshold slider.
- Rule-based thumbs and OK detection are heuristics; training the model on your own hand is more reliable.
# Hand_Vision
