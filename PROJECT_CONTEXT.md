# Project context and technical handover

## Scope and milestone history

This Windows desktop application turns one webcam-tracked hand into mouse, media, safety, and Help actions. The current baseline is Milestone 6 at `e984d7b`. The runtime entry point is `python -m src.preview`. Setup and launch commands are in [README.md](README.md).

| Milestone | Delivered capability |
| --- | --- |
| 1 | Webcam preview, MediaPipe hand tracking, palm marker, and side HUD. |
| 2 | Keytic ONNX pose classifier and hybrid pose experiments. The classifier remains available as a standalone module. |
| 3 | Dynamic gesture state, smoothing, docked Help, Windows mouse dispatch, click/drag/scroll, and safety releases. |
| 4 | Per-frame geometric controls, right click, media commands, and refined timing, cursor, and Help behavior. |
| 5 | In-memory session events, local TF-IDF Help, and procedural gesture demonstrations. |
| 6 | Repeatable laptop evaluation, Markdown report, Windows demo launcher, and evaluation tests. |

## Live architecture

```mermaid
flowchart TD
    Camera["OpenCV webcam and mirrored frame"] --> Landmarks["MediaPipe HandLandmarker"]
    Landmarks --> Rules["Landmark geometry and gesture state"]
    Rules --> Dispatch["Cursor filtering and Windows dispatch"]
    Rules --> Preview["OpenCV HUD and Help panel"]
    Dispatch --> Events["LiveEventLog"]
    Preview --> Events
    Events --> RAG["Local TF-IDF worker"]
    Guides["Markdown knowledge"] --> RAG
    RAG --> Demo["Cited answer and gesture animation"]
```

- `preview.run(camera_index, model_path, live=False)` owns the camera, Windows controllers, global hotkey, Help worker, and window. Capture is mirrored horizontally. Gesture timing uses monotonic seconds. The frame token is taken before capture, so a global stop can invalidate work already in flight.
- `HandTracker.detect(frame, now)` converts BGR to RGB and calls MediaPipe video-mode inference with strictly increasing millisecond timestamps. The pretrained asset is **`models/hand_landmarker.task`**. The tracker allows one hand and sets detection/presence/tracking confidence to 0.45/0.45/0.40. Output is two 21 × 3 arrays (normalized image and world landmarks), or `None`.
- `gesture_recognizer.task` is a different MediaPipe asset and is absent from the current runtime. The historical comparison implementation is `KeyticPoseModel` with `model_quantized.onnx`, `config.json`, and an optional `preprocessor_config.json`. Its `PoseWorker` can score cropped hand images outside the live path. There is no ONNX fusion, confirmation, or frame throttle in the current preview loop.
- `LandmarkPoseTracker.update(world, image_points)` emits a `Pose` and exposes `right_released`. The camera palm is the mean image XY at indices 0, 5, 9, 13, 17. Gesture distances use image Y scaled by height/width where camera-space coordinates are needed. V-scroll uses the mean of index and middle fingertips 8 and 12. Volume uses index fingertip 8. The dispatcher receives the original normalized camera palm.
- `GesturePreview.update(...)` turns pose, centers, time, and armed state into a `PreviewState` with actions, timers, mouse/media events, scroll deltas, and display flags. `MouseControl.apply(token, state, pose, camera_center, now=...)` applies eligible input and returns a click event for visual confirmation when one is sent.
- The UI renders the skeleton and yellow **raw detected palm** marker, camera mapping box, FPS, pose, armed status, timers, and Help. Cursor smoothing belongs to `MouseControl`. A delivered click flashes a ring for 0.22 s. Gesture feedback lasts 0.8 s.

## Exact pose rules

Define palm axis as world landmark 9 minus 0, with length **L**. Each finger extension score is the projection of tip minus PIP onto that axis divided by its squared length. Tips are 8/12/16/20 and PIPs are 6/10/14/18. A negative score means curled. An axis squared below `1e-12` produces `NO_HAND`.

| Pose | Rule and precedence |
| --- | --- |
| Thumbs down | All four extension scores < 0. In aspect-corrected image XY, thumb-tip Y minus the greater of wrist Y and thumb landmark 2 Y must exceed 0.24 × image 0-to-9 distance. Thumb-tip Y minus landmark 3 Y must exceed 0.12 × that distance. Evaluated first among curled poses. |
| Fist | All four scores < 0, thumb tip within strictly 0.80 L of landmark 9 and the thumb is not outward. Evaluated before pinch even when fingertips overlap. |
| Thumb-index pinch | Tip gap / L < 0.41 to enter, ≤ 0.47 to retain an existing left pinch. Leaving the band releases that pinch unless a higher-priority pose has already superseded it. |
| Thumb-middle pinch | Middle gap / L < 0.41 and strictly smaller than the index gap to enter, ≤ 0.47 to retain an existing right pinch. A direct transition between left and right pinch resolves through `UNKNOWN`; it does not count as a clean right release. |
| V scroll | Index and middle scores > 0.06, ring and pinky scores < 0. A new pinch can beat a new V candidate. An already active V takes precedence over new pinch entry while its V geometry remains valid. Requires three consecutive V candidates. |
| Open palm | All four scores > 0.10, all four fingers pass straightness checks, and thumb is outward. |
| Four-finger Help | Same four-finger checks as open palm. Thumb fails outward test and is within strictly 0.65 L of index MCP 5 or middle MCP 9. |
| Point and L-shape | Index score > 0.10, index passes straightness checks, remaining three scores < 0, and thumb-index gap > 0.47 L. Outward thumb plus image tip 8 above PIP 6 gives `L_SHAPE`. Otherwise `POINT`, used for neutral reset without a dedicated command. |
| Unknown and no hand | Unmatched geometry yields `UNKNOWN`. Missing landmarks or a degenerate palm axis yield `NO_HAND`. |

Straightness requires MCP–PIP–DIP cosine < −0.8, PIP–DIP–tip cosine < −0.7, and wrist-to-tip distance exceeding wrist-to-PIP by > 0.12 L. With palm width defined from pinky MCP 17 to index MCP 5, outward thumb requires a lateral projection > 1.20 widths from the pinky origin, distance from index MCP > 0.28 widths, greater distance from pinky MCP than index MCP, and wrist-to-thumb-tip distance > 0.85 L. Palm widths below `1e-6` fail this test.

## Command timing, cursor response, and safety

| Action | Runtime contract |
| --- | --- |
| Move | Ordinary tracked input in armed mode moves the cursor unless command state or pose suppresses it. Default camera box x 0.18–0.85, y 0.15–0.78. A 1.02× reach scale tightens effective bounds inside the drawn box. Mapping clamps to physical Windows virtual desktop pixels, including negative origins for extra monitors. |
| Cursor smoothing | `CursorSmoother` uses a 1.8 Hz base cutoff, 2.0 Hz velocity cutoff, and 20.0 speed gain per axis. Low velocity suppresses noise; higher velocity increases response. On reaching or departing a clamped edge it snaps that axis. Duplicate pixel writes are suppressed. |
| Left click/double-click | A tracked release before 0.35 s clicks unless the transition is to fist or mute. Two qualifying clicks within 350 ms and 4 px reuse the previous target, with individual button clicks sent to Windows. |
| Right click | Clean release before 0.40 s; cooldown 0.350 s. The tracker rejects right releases into another pinch, fist, mute, or missing tracking. |
| Pinch aiming and drag | Pinch starts from current OS cursor position with 15% palm movement sensitivity. Quick-click recovery starts from 25% motion gain and blends over 80 ms. A left pinch still held at 0.35 s presses once at the current aim. The hand-to-cursor offset prevents a jump; subsequent movement uses exponential smoothing with a 35 ms time constant. A tracked exit from left pinch drops. |
| Scroll | Cursor pauses in V pose. EMA alpha 0.45, deadzone 0.004 image units, dominant axis per update with vertical winning ties. OS dispatch uses 120 ticks per frame width, separate fractional remainders, and a 1/60 s minimum interval between emissions. |
| Play/Pause | Armed open palm for 2.0 s within 0.025 frame widths of its starting point. HUD timer appears after 0.35 s. Leaving the pose or leaving the radius starts a new eligibility cycle. Cursor remains movable. |
| Mute | Armed steady thumbs down for 0.50 s, immediate cursor pause, 1.20 s cooldown, and a neutral open/point reset to repeat. One ambiguous/missing frame can be bridged within 150 ms from the gap, with a second consecutive gap clearing the hold. |
| Volume | Armed L-shape for 0.10 s pauses cursor. A fingertip delta counts only when abs(dy) > 1.4 × abs(dx). Movement accumulates up to ±0.040 frame widths, consumes 0.020 per step, and dispatches at intervals ≥ 0.080 s. Up raises volume and down lowers it. |
| Help | Four fingers held steady for 0.45 s in either arm state, 1.20 s gesture cooldown. Cursor pauses after 0.15 s of the hold when armed. An open, point, or unknown pose clears the Help latch. Mute and Help steady holds require frame-to-frame displacement ≤ 0.40 frame widths per second times elapsed time and distance ≤ 0.027 from the hold origin. |
| Fist emergency stop | Armed closed fist for 2.5 s. Up to three consecutive `UNKNOWN`/`NO_HAND` frames within 150 ms from the first ambiguous frame can preserve the countdown. STOP fires on a confirmed fist frame. An open hand resets the countdown immediately. Stop disarms, invalidates old tokens, and releases held left input. |

- **Space** toggles armed state with the preview focused and resets gesture input. Startup is disarmed unless explicitly passed `--live`. **H** toggles Help directly in either mode. Help text editing consumes ordinary keys, including Space/H/Q, while active.
- **Esc** disarms and exits even in the question editor. **Q** exits when outside the editor. Closing the window or unwinding after a capture error runs cleanup. **Ctrl+Alt+S** is global and disarms/releases while leaving the preview running.
- The first missing frame invalidates pending click/drag state and releases a held left button immediately, independently of the fist countdown grace. A hand returning in pinch must first leave pinch before it can start a new click or drag. Tracking loss preserves the armed state. The explicit `tracking_lost()` method also increments the frame generation.
- Mouse dispatch checks armed state and matching generation under a lock. Media key dispatch is blocked while disarmed, while a left drag is held, or while a fist is active. The lifecycle owner releases input on orderly shutdown.

## Help and session data

`LiveEventLog` synchronously appends to a locked, 50-entry bounded deque. Each immutable `LiveEvent` carries `name`, local wall-clock `timestamp`, and `detail`. `snapshot()` returns an oldest-to-newest tuple. Event names are `mode_armed`, `mode_disarmed`, `drag_started`, `drag_dropped`, `tracking_lost_release`, `emergency_stop_fist`, `emergency_stop_hotkey`, `play_pause_toggled`, `mute_toggled`, `volume_adjusted`, and `help_opened`.

`LiveRagAssistant` loads the two Markdown files on first use, splits them at H2/H3 headings, and extracts optional demo IDs from section comments. Repeated headings increase their weight in the search corpus. Scikit-learn TF-IDF uses English stop words, unigrams/bigrams and cosine similarity. A standard-library scorer is used when sklearn is absent. The top two are eligible if their score is at least max(0.10, 0.35 × best), with the top section as fallback for a positive best score. A zero match returns a short prompt to try another phrase. Knowledge citations and the newest relevant session event per applicable group are appended to the response. The answer is assembled from retrieved text.

`ask_async(question)` submits to a single worker and returns a Future for `RagResponse(answer, citations, gesture_demo_id)`; `answer(question)` is synchronous. The panel limits itself to one pending query and polls completed work each frame. Keys 1/2/3 submit presets, Enter opens/submits the editor, Backspace edits, empty Enter exits editing, and Tab replays a matched demo. The preview draws `render_frame(demo_id, elapsed)` as a 360 × 174 BGR image. Elapsed time clamps to 0–3.5 s and the panel caches the last frame. Retrieval runs off the frame loop; animation drawing and composition run on the preview thread.

## Repository map

| Path | Responsibilities and interfaces |
| --- | --- |
| `src/__init__.py` | Python package marker. |
| `src/preview.py` | `main()` parses camera/model/live flags. `run()` owns capture and lifecycle. `draw_hand`, `draw_timer`, `draw_cheat_sheet`, and `compose_preview` turn frames/state into the HUD. `handle_help_key` and `HelpAssistantPanel` manage Help input, Future polling and animation. |
| `src/tracking.py` | `HandTracker.detect` produces image/world landmarks. `crop_hand` returns a clipped BGR crop for classifier use. `PalmSmoother.update` is a separate landmark smoother retained outside the live cursor path. |
| `src/gestures.py` | `palm_center`, `joint_cosine`, `thumb_is_outward`, `classify`, `LandmarkPoseTracker`, `GesturePreview`, `PreviewState`, `CursorSmoother`, and pose/event enums implement geometry, temporal state, and filtering. |
| `src/os_control.py` | `DesktopMapping.windows()/position()` read virtual desktop geometry and map camera XY. `MouseControl` gates input, tracks button state, manages frame generation, smooths pointer/drag, emits OS commands, and records events. |
| `src/pose_model.py` | `KeyticPoseModel.preprocess/predict` converts crop BGR to RGB, bilinearly resizes (default 224 × 224), normalizes to [−1, 1], creates float32 NCHW and returns softmax label/confidence plus inference time in `Prediction`. `PoseWorker.update` polls at most one in-flight crop, allows a submission every four frames, and expires results after 1 s. |
| `src/live_events.py` | `LiveEvent` and `LiveEventLog.record/snapshot` provide bounded session history. |
| `src/rag_assistant.py` | `GuideSection`, `RagResponse`, TF-IDF scorers and `LiveRagAssistant.answer/ask_async` provide cited local answers and optional demo IDs. |
| `src/gesture_animator.py` | `LABELS`, `DURATION`, and `render_frame` define ten action demonstrations using joint interpolation, arrows, highlights, and countdown rings. |
| `knowledge/gesture_guide.md` | Action and hotkey instructions searchable by Help, with demo IDs in Markdown comments. |
| `knowledge/troubleshooting.md` | Tracking-loss, stop, steady-palm and camera box explanations with demo IDs. |
| `scripts/evaluate_metrics.py` | `InputRecorder`, synthetic `hand/landmarks`, and `Replay.frame` drive existing components without desktop input. `measure_jitter/control/rag/accidental_triggers/drags` collect samples. `Evaluation`, `evaluate`, `format_report`, and `main` aggregate, print and save the report. |
| `tests/test_os_control.py` | 19 `MouseControlTests` for pinch timing and hysteresis, right/left cancellation paths across shared state, dragging, mapping, scroll, stale frames, double-click placement and emergency releases. |
| `tests/test_media_controls.py` | 15 `MediaControlTests` for geometry, media/Help holds, grace windows, right click, volume, cursor edges, and overlay composition. |
| `tests/test_rag_assistant.py` | 7 `LiveRagTests` for bounded history, citations/live grounding, TF-IDF fallback, background queries, animation, and editor replay. |
| `tests/test_evaluation.py` | 3 `EvaluationTests` run a fixed desktop replay and validate metric bounds, exact replay outcomes, and Markdown/stdout output. |
| `run_demo.bat` | Switches to project directory and runs `.venv\Scripts\python.exe -m src.preview` with forwarded arguments. Reports missing venv, pauses on error and propagates exit status. |
| `EVALUATION_REPORT.md` | Generated measured metrics with sample counts and workload definitions. |
| `README.md` | Windows setup, model download, demo, gesture cheat sheet, Help usage, and evaluation commands. |
| `requirements.txt` | MediaPipe, NumPy, ONNX Runtime, Pillow, pynput, and scikit-learn. OpenCV is pulled in through MediaPipe. |
| `.gitignore` | Excludes the local environment, bytecode, model assets, and `.env`. Model weights are installed locally. |

## Measured baseline and verification

The generated report records Windows 11, Python 3.13.12, and a 1920 × 1080 virtual desktop.

| Metric | Workload | Recorded result |
| --- | --- | --- |
| Cursor jitter | 200 stationary samples at 60 FPS, seed 6, noise σ = 0.0015 normalized units per axis | 5.272 px raw RMS, 1.930 px filtered RMS, **63.39% reduction** |
| Control latency | 1,000 timed frames after 60 warm-up frames | p50 **0.209850 ms**, p95 **0.510890 ms**, max 1.922900 ms |
| RAG latency | 50 queries across five prompts after index warm-up | p50 **3.352150 ms**, p95 **4.263035 ms**, max 4.659800 ms |
| Accidental triggers | 500 negative frames including motion, short rests, twitches, fist passes and thumbs-down passes | **0**, or 0.00% false-positive frames |
| Drag outcome | 40 normal drops and 10 first-missing-frame releases | **50/50**, including **10/10** clean tracking-loss releases |

Control timing begins with prepared synthetic landmarks and ends at in-memory dispatch. Camera capture, MediaPipe inference, UI rendering, and Windows input injection fall outside that interval. RAG includes worker scheduling and retrieval. The Milestone 6 baseline passed all 44 unittest tests. To reproduce use `python -m scripts.evaluate_metrics` and `python -m unittest discover -s tests -v` inside the configured environment.

## Future dashboard integration contracts

These are design boundaries for future work. The current application has an in-process API and a Windows preview, with no HTTP server or remote control endpoints.

| Capability | Safe adapter contract |
| --- | --- |
| Read session history | Share the same `LiveEventLog` instance inside the engine process. Call `snapshot()` off the capture path and serialize name, timestamp and detail. It contains at most 50 entries and has no persistent IDs. For polling or push delivery, assign sequence IDs and session IDs in the adapter if strict deduplication is needed. |
| Ask Help | Submit a validated text question via the existing `ask_async` worker and wait outside the capture loop. Serialize answer, citation list, and optional demo ID. Bound adapter concurrency because the executor itself can queue submissions. Treat resulting text as display data. |
| Read or set armed state | Read `MouseControl.armed`. Serialize arm/disarm intents through the engine owner so they have explicit desired-state semantics. Invoke the existing toggle and gesture reset only for an authorized state transition; avoid a concurrent stale read followed by toggle. Start disarmed by default and report the engine's resulting state. |
| Stop controls vs exit engine | `MouseControl.stop()` disarms and releases immediately while the session stays alive. Exit should first stop controls, then have the lifecycle owner unwind the loop, hotkey, tracker, assistant and camera. Keep a single owner for camera and OS input. A separate process requires an explicit IPC bridge to access session objects. |

Keep local emergency controls available independently of the dashboard. Require explicit local authorization for OS input control and keep local state authoritative. Read events and handle request/response serialization outside frame dispatch. Reuse the existing cadence, classifier, state machine, frame-token checks, and release paths.
