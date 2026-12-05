# ML-Based Hand Gesture Control

Windows mouse, media, and safety gestures use MediaPipe landmarks on every captured frame. The live preview requires only the MediaPipe model. Cursor motion uses a One Euro filter and a camera box spanning x = 0.18�0.85 and y = 0.15�0.78. A 1.02� reach scale maps the inner edges to the outermost pixels of the Windows virtual desktop. The yellow marker shows the detected palm center.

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
.\run_demo.bat
```

After setup, double-click **run_demo.bat** in File Explorer. The launcher uses
the project's virtual environment and starts in the project folder so it can
find the default model. Press **Space** to arm controls and **H** to open Help.


The preview starts in **DISARMED (SAFE)** mode. Focus the preview and press **Space** to toggle **ARMED (LIVE)**. To start armed, run `.\.venv\Scripts\python.exe -m src.preview --live`.

Press **Ctrl+Alt+S** to disarm and release a held mouse button even when another window has focus. Holding a confirmed closed fist steady for 2.5 seconds also disarms. Press **Esc** or **Q** in the preview to disarm and exit, or close the window. The first missing tracking frame cancels a pending click and releases a held mouse button. The Emergency Stop countdown retains its brief flicker grace.

Press **H** in the preview to toggle the gesture cheat sheet. If the default camera cannot open, close other apps using the camera, check Windows camera permissions, or retry with `--camera 1`.

## Gesture and hotkey cheat sheet

| Gesture or hotkey | Action |
| --- | --- |
| Open hand | Move Cursor. Free cursor tracking uses each camera frame and clamps at the active mapping edges. |
| Quick thumb + index pinch | Left Click. Enter below 0.41 and release above 0.47 palm lengths. Release before 0.35 s to click. The cursor anchors on entry, uses 15% motion while pinched, and recovers over 80 ms. Clicks within 350 ms and 4 px use the same spot. |
| Thumb + index pinch held for 0.35 s | Drag & Drop. The button starts at the current cursor and follows palm movement. Release above 0.47 palm lengths, lose tracking, or disarm to drop. |
| Two-finger V | Move up/down or left/right to scroll. |
| Quick thumb + middle pinch | Right Click. Enter below 0.41 palm lengths when the middle tip is closer to the thumb than the index tip. Release above 0.47 within 0.40 s. Uses the same cursor anchor and damping with a 350 ms cooldown. |
| Steady open palm for 2.0 s | Extend all five fingers and keep the palm within 0.025 frame widths of its starting point. The Play/Pause timer appears after 0.35 s. Move outside the radius or leave the pose before repeating. |
| L-Shape up / down | Extend the index upward and thumb outward with the other fingers curled. After 0.10 s, the cursor freezes. Vertical index fingertip movement adjusts volume in small steps. Horizontal movement and its incidental vertical drift are ignored. |
| Steady thumbs down for 0.50 s | Freeze the cursor and toggle system mute with a 1.20 s cooldown. A single ambiguous frame within 150 ms preserves the hold. |
| Four extended fingers with thumb tucked for 0.45 s, or H | Toggle the on-camera Help overlay in either arm mode. The gesture has a 1.20 s cooldown. |
| Space | Arm / Disarm. |
| Esc / Ctrl+Alt+S | Immediate Stop. Esc also exits the preview. |
| Closed fist for 2.5 s | Curl all four fingers below their middle joints and fold the thumb inward. Emergency Stop disarms controls and releases a held mouse button. Up to three ambiguous frames within 150 ms preserve the countdown. Opening the hand resets it immediately. |

Mouse and media commands require **ARMED (LIVE)**. Return to a neutral pose before repeating Mute or Help. The preview flashes a ring and **Right Click!** when Windows receives the right click.

Run the full automated suite with mock mouse and keyboard controllers. The tests require no webcam and generate no desktop input.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`src/pose_model.py` implements the [publisher's preprocessing](https://huggingface.co/keytic/hand_gestures_onnx/blob/main/onnx_inference.py): RGB, bilinear resize to 224 × 224, scale by 1/255, normalize with mean and standard deviation of 0.5, and pack as float32 NCHW (1 × 3 × 224 × 224). It reads class IDs from `id2label` in `config.json` and applies softmax to the logits. To add another checkpoint, implement the same `predict(crop)` interface with that checkpoint's preprocessing and label mapping.

## Milestone 5 — Live RAG Help and gesture demos

Install the dependencies and start the Windows preview.

```powershell
pip install -r requirements.txt
python -m src.preview
```

1. Press **H** or hold four fingers with the thumb tucked for **0.45 seconds** to open Help.
   The cheat sheet appears on the left and the Live RAG Assistant appears on the right.
2. Press **1** for “Why did my drag drop?”, **2** for “How do I adjust volume and mute?”,
   or **3** for “How does emergency stop work?”. For a custom question, press **Enter**
   to start typing, use **Backspace** to edit, and press **Enter** again to submit.
   Press Enter with an empty input to leave the editor and restore the Help and arm shortcuts.
3. Read the answer and its citations. A matched gesture plays a **3.5-second** demo.
   Press **Tab** to replay it. **Esc** stops and exits. **Ctrl+Alt+S** disarms globally
   and keeps the preview open, including while you type.

The background worker searches the two Markdown files in `knowledge/` using TF-IDF
and cites relevant entries from the last 50 events in the current session. Search runs
locally and can use a standard-library TF-IDF fallback if scikit-learn is absent.
To see a tracking-loss citation, arm with Space, start a drag, move your hand out of
the frame, and ask demo question **1**.

## Milestone 6 - Laptop evaluation

| Metric | Measured result |
| --- | --- |
| Cursor jitter over 200 stationary frames | 5.272 px raw RMS to 1.930 px filtered RMS (63.39% reduction) |
| Control response over 1,000 frames | p50 0.209850 ms, p95 0.510890 ms, max 1.922900 ms |
| Live RAG response over 50 queries | p50 3.352150 ms, p95 4.263035 ms, max 4.659800 ms |
| Accidental triggers | 0 across 500 replay frames (0.00%) |
| Drag and drop | 50/50 passed (100.00%), including 10/10 clean releases after tracking loss |

Regenerate [EVALUATION_REPORT.md](EVALUATION_REPORT.md) from the project root.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_metrics
```

The benchmark replays deterministic synthetic landmarks through the live
gesture and control classes with in-memory input devices. Control timing covers
landmark classification through dispatch. RAG timing covers submitting a query
to the background worker through receiving its response, with the index warmed
up. Camera capture, model inference, rendering and Windows input injection are
outside the control timing interval.
