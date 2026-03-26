# Pinch Stylus (Thumb + Index) - MediaPipe + OpenCV

Track your thumb and index finger with a webcam. When you pinch them together, your fingertip becomes a stylus: the app draws on-screen in real time. Release to stop drawing.

## Features

- Webcam feed runs in a window
- Pinch-to-draw gesture (thumb tip + index tip)
- Drawing starts on pinch close, stops on pinch open
- Multiple colors (keys `1`, `2`, `3`)
- Drawing state persists (strokes are stored; the canvas is not “cleared every frame”)

## Tech

- MediaPipe Hands
- OpenCV
- NumPy

## Setup

1. Install Python 3.9+ (3.10+ recommended).
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

### Controls

- `1` / `2` / `3`: switch brush color
- `c`: clear canvas
- `q`: quit

## Tuning (common fixes)

### Hand not detected

- Face a window/lamp (MediaPipe needs decent lighting).
- Make sure your hand is within the camera view and not too close/far.
- If detection is still inconsistent, open `main.py` and reduce:
  - `min_detection_confidence`
  - `min_tracking_confidence`

### Drawing flickers (pinch threshold too tight)

Open `main.py` and tune:

- `PINCH_THRESHOLD_RATIO` (smaller = easier to trigger, larger = harder)
- `PINCH_RELEASE_FACTOR` (increase to make “release” less twitchy)

This project already uses hysteresis (press vs release thresholds) to reduce flicker.

### Canvas “clears” when you move

This project avoids per-frame clearing by drawing incrementally onto a persistent `canvas` image and storing strokes in a list. If you modify the code, keep that pattern:

- Don’t reinitialize the canvas every frame
- Append points to a stroke when pinched
- Stop appending when the pinch releases

## Implementation notes (touchscreen analogy)

The code samples fingertip coordinates at a fixed rate (`SAMPLE_HZ`), then maps the fingertip `(x, y)` from MediaPipe’s normalized coordinates into screen/canvas pixel coordinates—analogous to reading X/Y from a resistive touchscreen using ADC sampling.

