# ML-Based Hand Gesture Control

Milestone 3 previews the complete gesture set using MediaPipe hand tracking and the pretrained Keytic ONNX pose model. The mirrored preview draws the hand landmarks and a smoothed yellow palm-center marker. The side panel shows recognition results, the simulated action, the active mode, and both hold timers. All actions are simulated in the preview.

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

Focus the preview and press **H** to toggle the gesture cheat sheet or **Esc** / **Q** to quit. You can also close the window. If the default camera cannot open, close other apps using the camera, check Windows camera permissions, or retry with `--camera 1`.

## Milestone 3 gesture test

| Gesture | What to check |
| --- | --- |
| Move an open palm | MediaPipe tracks the marker every frame. A confirmed `palm` previews Move cursor, and moving beyond the deadzone resets the playback timer. |
| Hold an open palm steady | With the pose confirmed by both models, the HUD previews Play/Pause once after two seconds. |
| Pinch thumb and index finger, then release quickly | Keep the palm still and release before 0.35 s. Verify one Left Click after two consecutive open frames. |
| Hold or move while pinching, then release | Hold for at least 0.35 s or move the palm beyond 3.5% of the camera frame width. Verify Drag Start, Dragging, then Drop (Drag End) on release. Leave the frame mid-drag to test cancellation. |
| Extend index and middle fingers together | Keep the ring and pinky curled and the thumb relaxed or tucked. Move up or down to preview vertical scroll, and left or right to preview horizontal scroll. Check that delta and speed react to your movement, stationary hands stop producing scroll deltas, and leaving the pose resets the deadzone. |
| Swipe left or right | Move laterally by at least 10.5% of the camera frame width within 0.5 s, with at least twice as much horizontal as vertical motion. The HUD shows the swipe for 0.6 s, and a 0.9 s cooldown filters the return swing. Brief tracking gaps of up to 0.15 s preserve the motion history. Pinching, dragging, scrolling, and holding a fist block swipe detection. |
| Extend four fingers with the thumb tucked | Hold the pose steady for 0.65 s to toggle Help. Release the pose before repeating. Toggles have a 1.2 s gesture cooldown. `palm` or `fist` at 65% confidence can veto the pose. |
| Press H | Verify the cheat sheet opens beside the HUD, leaves the camera view clear, and updates Help Overlay ON/OFF. |
| Hold a closed fist | ONNX `fist` and the landmark pose together start the ten-second Emergency Stop timer. Open your hand or leave the frame to reset it. |
| Point your thumb down | ONNX `dislike` previews Mute / Unmute once at 55% confidence with landmark confirmation, or 65% on its own. A confident different label or loss of tracking rearms it. |

The ONNX worker classifies a padded crop of the detected hand, with at most one inference in flight. It discards results from previous landmark poses and ignores results older than 1 second. Open Palm and Fist require ONNX confirmation at 65% confidence. The latency shown measures ONNX Runtime execution in milliseconds.

`src/pose_model.py` implements the [publisher's preprocessing](https://huggingface.co/keytic/hand_gestures_onnx/blob/main/onnx_inference.py): RGB, bilinear resize to 224 × 224, scale by 1/255, normalize with mean and standard deviation of 0.5, and pack as float32 NCHW (1 × 3 × 224 × 224). It reads class IDs from `id2label` in `config.json` and applies softmax to the logits. To add another checkpoint, implement the same `predict(crop)` interface with that checkpoint's preprocessing and label mapping.
