# ML-Based Hand Gesture Control

Milestone 1 opens a mirrored webcam preview for one hand. It draws the 21 MediaPipe landmarks and a yellow palm-center marker smoothed with an exponential moving average. The HUD shows the recognized pose, the action it would trigger, and both hold timers. All actions are simulated in the HUD.

## Run on Windows

From this folder in PowerShell, create a virtual environment with a 64-bit Python installation. The project was developed against Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models | Out-Null
curl.exe --fail --location "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" --output models/hand_landmarker.task
.\.venv\Scripts\python.exe -m src.preview
```

Focus the preview and press **Esc** or **Q** to quit. You can also close the window. If the default camera cannot open, close other apps using the camera, check Windows camera permissions, or retry with `--camera 1`.

## Try the preview

| Gesture | What to check |
| --- | --- |
| Move an open palm | The yellow marker stays near the middle of the palm, and moving beyond the deadzone resets the playback timer. |
| Hold an open palm steady | After two seconds the HUD previews Play/Pause once. Try aiming at a small area of the window and pausing to check for accidental triggers. |
| Pinch thumb and index finger, then release | The HUD previews one left-click on release. Keep pinching for several seconds to check that it does not repeat. Move out of frame to check cancellation. |
| Extend four fingers with the thumb tucked | The HUD previews Open Help and resets the playback hold. |
| Hold a closed fist | The emergency stop timer reaches zero after ten seconds and previews the action once. Open your hand or leave the frame mid-hold to verify the reset. |

`src/tracking.py` runs the pretrained [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) and smooths the marker. `src/gestures.py` classifies poses from 3D landmarks and handles one-shot actions and timing. `src/preview.py` owns the webcam and draws the HUD.

## First GitHub push

Create an empty GitHub repository and substitute its HTTPS URL below. Run `git init -b main` first only if this folder is not already a Git repository.

```powershell
git add README.md .gitignore requirements.txt src
git commit -m "Build milestone 1 webcam gesture preview"
git remote add origin https://github.com/YOUR-USERNAME/ML-BASEDHANDGESTURE.git
git push -u origin main
```

If an `origin` is already configured, check it with `git remote -v` and skip the add command if it points to the right repository.
