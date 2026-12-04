# ML-Based Hand Gesture Control

Milestone 3 adds Windows mouse control using MediaPipe hand tracking and the pretrained Keytic ONNX pose model. The mirrored preview shows the hand landmarks, an adaptively smoothed yellow palm-center marker, and the active mapping box. The box uses 15% padding on each camera edge and maps to the Windows virtual desktop, including secondary monitors. The 360 px HUD shows live FPS, recognition results, gesture feedback, hold timers, and whether mouse control is armed.

## Run on Windows

From this folder in PowerShell, create a virtual environment with a 64-bit Python installation. The project was developed against Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
New-Item -ItemType Directory -Force models | Out-Null
if (-not (Test-Path models/hand_landmarker.task)) {
    curl.exe --fail --location --remove-on-error "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" --output models/hand_landmarker.task
    if ($LASTEXITCODE -ne 0) { throw "MediaPipe model download failed" }
}
$modelBase = "https://huggingface.co/keytic/hand_gestures_onnx/resolve/main"
foreach ($file in @("model_quantized.onnx", "config.json", "preprocessor_config.json")) {
    curl.exe --fail --location --remove-on-error "$modelBase/$file" --output "models/$file"
    if ($LASTEXITCODE -ne 0) { throw "Could not download $file" }
}
.\.venv\Scripts\python.exe -m src.preview
```

The preview starts in **DISARMED (SAFE)** mode. Focus the preview and press **Space** to toggle **ARMED (LIVE)**. To start armed, run `.\.venv\Scripts\python.exe -m src.preview --live`.

Press **Ctrl+Alt+S** to disarm and release a held mouse button even when another window has focus. Holding a confirmed closed fist for 10 seconds also disarms. Press **Esc** or **Q** in the preview to disarm and exit, or close the window. A tracking gap pauses gesture input for up to 200 ms. If the hand stays missing longer, the app releases a held button and keeps the current arm setting.

Press **H** in the preview to toggle the gesture cheat sheet. If the default camera cannot open, close other apps using the camera, check Windows camera permissions, or retry with `--camera 1`.

## Milestone 3 gesture test

| Gesture | What to check |
| --- | --- |
| Move an open palm | While armed, the Windows cursor follows the smoothed marker. Move to each corner of the mapping box to reach the corresponding virtual desktop corner. |
| Hold an open palm steady | With the pose confirmed by both models, the HUD previews Play/Pause once after two seconds. |
| Pinch thumb and index finger, then release quickly | Release before 0.35 s. Steer around the stabilized target at 15% sensitivity while pinching. The click fires at the adjusted position, and normal sensitivity returns over 70 ms. Look for the ring and `Left Click!` in the HUD. |
| Hold a pinch and move | Hold for at least 0.35 s to press the left button. The cursor starts dragging from its locked position and blends toward the hand over 100 ms. Release the pinch to drop. Repeat the drag and test releasing the button by leaving the camera frame, pressing Space, or pressing Ctrl+Alt+S with a different window focused. |
| Extend index and middle fingers together | Keep the ring and pinky curled and the thumb relaxed or tucked. While armed, move up or down for vertical scrolling and left or right for horizontal scrolling in an app that supports it. Hold still to stop scrolling. |
| Swipe left or right | Move laterally by at least 10.5% of the camera frame width within 0.5 s, with at least twice as much horizontal as vertical motion. The HUD shows the swipe for 0.6 s, and a 0.9 s cooldown filters the return swing. Brief tracking gaps of up to 0.15 s preserve the motion history. Pinching, dragging, scrolling, and holding a fist block swipe detection. |
| Extend four fingers with the thumb tucked | Hold the pose steady for 0.65 s while ONNX confirms `four`. Release the pose before repeating. Toggles have a 1.2 s gesture cooldown. |
| Press H | Verify the cheat sheet opens beside the HUD, leaves the camera view clear, and updates Help Overlay ON/OFF. |
| Hold a closed fist | ONNX `fist` and the landmark pose together start the ten-second Emergency Stop timer. The HUD switches to DISARMED (SAFE) when the timer completes. Open your hand or leave the frame before completion to reset it. |
| Point your thumb down | ONNX `dislike` previews Mute / Unmute once at 55% confidence with landmark confirmation, or 65% on its own. A confident different label or loss of tracking rearms it. |

Play/Pause, Mute, and Swipes remain display-only for Milestone 4. The background ONNX worker classifies a fresh hand crop at most once every four processed frames, with at most one inference in flight. It reuses the latest matching prediction for up to one second. Play/Pause, Help, and the fist emergency stop require ONNX confirmation at 65% confidence. Cursor movement, pinch, and scroll use landmarks. A held pinch starts dragging from the current cursor position. The ONNX latency shown measures runtime execution in milliseconds.

Run the automated mouse-control checks with a mock mouse. They require no webcam and generate no desktop input.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`src/pose_model.py` implements the [publisher's preprocessing](https://huggingface.co/keytic/hand_gestures_onnx/blob/main/onnx_inference.py): RGB, bilinear resize to 224 × 224, scale by 1/255, normalize with mean and standard deviation of 0.5, and pack as float32 NCHW (1 × 3 × 224 × 224). It reads class IDs from `id2label` in `config.json` and applies softmax to the logits. To add another checkpoint, implement the same `predict(crop)` interface with that checkpoint's preprocessing and label mapping.
