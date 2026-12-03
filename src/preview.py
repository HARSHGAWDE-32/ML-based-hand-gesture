import argparse
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .gestures import (
    MIN_POSE_CONFIDENCE, GesturePreview, LandmarkPoseTracker, Pose, combine_pose, palm_center,
)
from .pose_model import KeyticPoseModel, PoseWorker
from .tracking import HandTracker, PalmSmoother, crop_hand


WINDOW = "Hand Gesture Preview"
PANEL_WIDTH = 360
HELP_WIDTH = 360
PANEL_MIN_HEIGHT = 550
FONT = cv2.FONT_HERSHEY_SIMPLEX
TEAL = (193, 214, 85)
TEXT = (245, 245, 240)
MUTED = (171, 167, 156)
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
HAND_CHAINS = (
    (0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
    (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0),
)
HELP_ROWS = (
    ("Open palm", "Cursor / hold 2s: Play/Pause"),
    ("Pinch", "Tap: Click / hold or move: Drag"),
    ("Release pinch", "Drop the dragged item"),
    ("Two fingers", "Scroll up, down, left, or right"),
    ("Quick hand swipe", "Swipe Left / Right"),
    ("Thumbs down", "Mute / Unmute"),
    ("Four fingers held 0.65s", "Toggle Help"),
    ("Fist held 10s", "Emergency Stop"),
)


def draw_hand(frame, landmarks, smoothed):
    height, width = frame.shape[:2]
    pixels = np.rint(landmarks[:, :2] * (width, height)).astype(np.int32)
    palm_size = max(np.linalg.norm(pixels[0] - pixels[9]),
                    np.linalg.norm(pixels[5] - pixels[17]))
    dot = int(np.clip(round(palm_size / 45), 1, 3))
    thickness = min(dot, 2)
    skeleton = frame.copy()
    for chain in HAND_CHAINS:
        cv2.polylines(skeleton, [pixels[list(chain)]], False, TEAL, thickness, cv2.LINE_AA)
    cv2.addWeighted(skeleton, 0.65, frame, 0.35, 0, dst=frame)
    for point in pixels:
        cv2.circle(frame, tuple(point), dot, (221, 245, 224), -1, cv2.LINE_AA)

    marker = tuple(np.rint(smoothed * (width, height)).astype(int))
    yellow = (48, 224, 255)
    cv2.circle(frame, marker, dot + 8, (29, 31, 34), 3, cv2.LINE_AA)
    cv2.circle(frame, marker, dot + 8, yellow, 1, cv2.LINE_AA)
    cv2.circle(frame, marker, dot + 2, yellow, -1, cv2.LINE_AA)


def draw_timer(panel, label, y, remaining, duration, color):
    cv2.putText(panel, label, (24, y), FONT, 0.52, TEXT, 1, cv2.LINE_AA)
    countdown = f"{remaining:.1f} / {duration:g} s"
    text_width = cv2.getTextSize(countdown, FONT, 0.48, 1)[0][0]
    right = PANEL_WIDTH - 24
    cv2.putText(panel, countdown, (right - text_width, y),
                FONT, 0.48, MUTED, 1, cv2.LINE_AA)
    cv2.rectangle(panel, (24, y + 12), (right, y + 19), (61, 56, 49), -1)
    progress = np.clip(1 - remaining / duration, 0.0, 1.0)
    filled = round((right - 24 + 1) * progress)
    if filled:
        cv2.rectangle(panel, (24, y + 12), (24 + filled - 1, y + 19), color, -1)


def draw_cheat_sheet(height):
    drawer = np.full((height, HELP_WIDTH, 3), (36, 32, 26), dtype=np.uint8)
    cv2.line(drawer, (0, 0), (0, height - 1), (110, 100, 78))
    cv2.putText(drawer, "Gesture Cheat Sheet", (24, 39), FONT, 0.82, TEXT, 2, cv2.LINE_AA)
    cv2.line(drawer, (24, 55), (HELP_WIDTH - 24, 55), (110, 100, 78))
    for index, (gesture, action) in enumerate(HELP_ROWS):
        y = 81 + 53 * index
        cv2.putText(drawer, gesture, (24, y), FONT, 0.56, TEAL, 1, cv2.LINE_AA)
        cv2.putText(drawer, action, (24, y + 21), FONT, 0.50, TEXT, 1, cv2.LINE_AA)
    cv2.line(drawer, (24, height - 40), (HELP_WIDTH - 24, height - 40), (110, 100, 78))
    cv2.putText(drawer, "H: Close Help", (24, height - 20), FONT, 0.48, MUTED, 1, cv2.LINE_AA)
    return drawer


def compose_preview(frame, landmark_pose, prediction, pose, state, model_error=False):
    height, width = frame.shape[:2]
    canvas_height = max(height, PANEL_MIN_HEIGHT)
    hud_end = width + PANEL_WIDTH
    canvas_width = hud_end + (HELP_WIDTH if state.help_visible else 0)
    canvas = np.full((canvas_height, canvas_width, 3), (27, 24, 21), dtype=np.uint8)
    top = (canvas_height - height) // 2
    canvas[top:top + height, :width] = frame
    if state.help_visible:
        canvas[:, hud_end:] = draw_cheat_sheet(canvas_height)
    panel = canvas[:, width:hud_end].copy()
    cv2.line(panel, (0, 0), (0, canvas_height - 1), (71, 65, 56))
    cv2.putText(panel, "Gesture preview", (24, 39), FONT, 0.81, TEXT, 2, cv2.LINE_AA)
    cv2.line(panel, (24, 55), (PANEL_WIDTH - 24, 55), (61, 56, 49))
    onnx_result = "Waiting for prediction"
    if model_error:
        onnx_result = "Inference failed (see terminal)"
    elif prediction is not None:
        onnx_result = f"{prediction.label} | {prediction.confidence:.1%} | {prediction.inference_ms:.1f} ms"
    elif landmark_pose is Pose.NO_HAND:
        onnx_result = "No hand"
    rows = (
        ("MediaPipe landmark pose", landmark_pose.value, TEXT),
        ("ONNX label / confidence / inference", onnx_result, TEXT),
        ("Final gesture", pose.value, TEXT),
        ("Would trigger", state.action, TEAL),
        ("Active mode", state.mode, TEXT),
    )
    for index, (label, value, color) in enumerate(rows):
        y = 79 + 50 * index
        cv2.putText(panel, label, (24, y), FONT, 0.47, MUTED, 1, cv2.LINE_AA)
        value_width = cv2.getTextSize(value, FONT, 0.61, 1)[0][0]
        scale = 0.61 * min(1.0, (PANEL_WIDTH - 48) / max(1, value_width))
        cv2.putText(panel, value, (24, y + 23), FONT, scale, color, 1, cv2.LINE_AA)
    if state.scroll_delta:
        metrics = f"Delta {state.scroll_delta:+.1%} | Speed {state.scroll_speed:.0%}/s"
        cv2.putText(panel, metrics, (24, 324), FONT, 0.44, MUTED, 1, cv2.LINE_AA)
    draw_timer(panel, "Play/Pause hold", 357, state.play_remaining,
               GesturePreview.PLAY_SECONDS, TEAL)
    draw_timer(panel, "Emergency Stop hold", 413, state.stop_remaining,
               GesturePreview.STOP_SECONDS, (102, 166, 252))
    help_status = "ON" if state.help_visible else "OFF"
    cv2.putText(panel, f"Help Overlay: {help_status}", (24, 473), FONT, 0.53, TEXT, 1, cv2.LINE_AA)
    footer = canvas_height - 20
    cv2.line(panel, (24, footer - 20), (PANEL_WIDTH - 24, footer - 20), (61, 56, 49))
    cv2.putText(panel, "H: Toggle Help   Esc / Q: Exit", (24, footer), FONT, 0.48, MUTED, 1, cv2.LINE_AA)
    canvas[:, width:hud_end] = panel
    return canvas


def run(camera_index, model_path, pose_model_dir):
    if not model_path.is_file():
        raise RuntimeError(f"Model file missing: {model_path}. See README.md for the download command.")
    pose_model = KeyticPoseModel(pose_model_dir)
    camera = cv2.VideoCapture(camera_index)
    window_open = False
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}. Check camera access or use --camera.")
        with HandTracker(model_path) as tracker, PoseWorker(pose_model) as worker:
            smoother = PalmSmoother()
            gestures = GesturePreview()
            pose_tracker = LandmarkPoseTracker()
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            window_open = True
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera stopped returning frames.")
                now = monotonic()
                frame = cv2.flip(frame, 1)
                detection = tracker.detect(frame, now)
                landmarks, world, raw_center = None, None, None
                smoothed = None
                if detection is None:
                    smoother.update(None)
                else:
                    landmarks, world = detection
                    x, y = palm_center(landmarks)
                    height, width = frame.shape[:2]
                    raw_center = (x, y * height / width)
                    smoothed = smoother.update(landmarks, now)
                landmark_pose = pose_tracker.update(world)
                previous_error = worker.error
                prediction = worker.update(frame, landmarks, landmark_pose, now, crop_hand)
                if worker.error is not None and previous_error is None:
                    print(f"ONNX inference failed: {worker.error}")
                pose = combine_pose(landmark_pose, prediction)
                mute_released = (
                    prediction is not None and prediction.confidence >= MIN_POSE_CONFIDENCE
                    and prediction.label != "dislike"
                )
                state = gestures.update(pose, raw_center, now, mute_released=mute_released,
                                        landmark_pose=landmark_pose,
                                        pinch_releasing=pose_tracker.pinch_releasing)
                if smoothed is not None:
                    draw_hand(frame, landmarks, smoothed)
                cv2.imshow(WINDOW, compose_preview(frame, landmark_pose, prediction, pose,
                                                    state, model_error=worker.error is not None))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord("h"), ord("H")):
                    gestures.toggle_help(now)
    finally:
        camera.release()
        if window_open:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Preview hand gestures with a webcam.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="MediaPipe Hand Landmarker model")
    parser.add_argument("--pose-model-dir", type=Path, default=DEFAULT_MODEL.parent,
                        help="Directory containing Keytic ONNX weights and config.json")
    args = parser.parse_args()
    try:
        run(args.camera, args.model, args.pose_model_dir)
    except (RuntimeError, OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Preview error: {error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
