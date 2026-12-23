# Gesture Minesweeper
A webcam-controlled Minesweeper game built with MediaPipe + OpenCV.

## Controls
- Move your hand to move the on-screen cursor.
- **Peace sign** (index + middle finger up): toggle a flag on the hovered tile.
- **Fist**: reveal/destroy the hovered tile.
- The game closes automatically if your face is not detected for a short duration.
- Optional keyboard controls:
  - `r`: restart game
  - `q` or `Esc`: quit

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python main.py
```

## Notes
- Grant camera permission to your terminal/Python app on macOS if prompted.
- Keep one hand visible for stable gesture recognition.
- Face detection is used as a presence check; if your face leaves the frame, the app exits.
