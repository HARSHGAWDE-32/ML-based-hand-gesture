import argparse
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .gestures import (
    MIN_POSE_CONFIDENCE, GesturePreview, LandmarkPoseTracker, MouseEvent, Pose, TrackingGrace,
    combine_pose, palm_center,
)
from .os_control import DesktopMapping, MouseControl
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
    ("Pinch", "Tap: Click / hold 0.35s: Drag"),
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
    for chain in HAND_CHAINS:
        cv2.polylines(frame, [pixels[list(chain)]], False, TEAL, thickness, cv2.LINE_AA)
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


def compose_preview(frame, landmark_pose, prediction, pose, state, model_error=False,
                    *, armed=False, fps=0.0, click_flash=False):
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
    fps_label = f"{fps:4.1f} FPS"
    fps_width = cv2.getTextSize(fps_label, FONT, 0.55, 1)[0][0]
    cv2.putText(panel, fps_label, (PANEL_WIDTH - 24 - fps_width, 39),
                FONT, 0.55, TEAL, 1, cv2.LINE_AA)
    cv2.line(panel, (24, 55), (PANEL_WIDTH - 24, 55), (61, 56, 49))
    onnx_result = "Waiting for prediction"
    if model_error:
        onnx_result = "Inference failed (see terminal)"
    elif prediction is not None:
        onnx_result = f"{prediction.label} | {prediction.confidence:.1%} | {prediction.inference_ms:.1f} ms"
    elif landmark_pose is Pose.NO_HAND:
        onnx_result = "No hand"
    action = "Click gesture" if state.action == MouseEvent.CLICK.value else state.action
    rows = (
        ("MediaPipe landmark pose", landmark_pose.value, TEXT),
        ("ONNX label / confidence / inference", onnx_result, TEXT),
        ("Final gesture", pose.value, TEXT),
        ("Gesture action", "Left Click!" if click_flash else action, TEAL),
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
    status = "ARMED (LIVE)" if armed else "DISARMED (SAFE)"
    cv2.putText(panel, status, (24, 501), FONT, 0.60,
                (102, 166, 252) if armed else TEAL, 2, cv2.LINE_AA)
    footer = canvas_height - 20
    cv2.line(panel, (24, footer - 21), (PANEL_WIDTH - 24, footer - 21), (61, 56, 49))
    cv2.putText(panel, "Space: Arm / Disarm   H: Help", (24, footer - 5), FONT, 0.44, MUTED, 1, cv2.LINE_AA)
    cv2.putText(panel, "Ctrl+Alt+S: Stop   Esc / Q: Exit", (24, footer + 4), FONT, 0.44, MUTED, 1, cv2.LINE_AA)
    canvas[:, width:hud_end] = panel
    return canvas


def run(camera_index, model_path, pose_model_dir, *, live=False):
    if not model_path.is_file():
        raise RuntimeError(f"Model file missing: {model_path}. See README.md for the download command.")
    pose_model = KeyticPoseModel(pose_model_dir)
    try:
        from pynput.keyboard import GlobalHotKeys
        from pynput.mouse import Button, Controller
    except ModuleNotFoundError as error:
        if error.name != "pynput":
            raise
        raise RuntimeError("Install pynput with pip install -r requirements.txt.") from error

    mapping = DesktopMapping.windows()
    mouse = MouseControl(Controller(), Button.left, mapping, live=live)
    camera = cv2.VideoCapture(camera_index)
    window_open = False
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}. Check camera access or use --camera.")
        with ExitStack() as stack:
            tracker = stack.enter_context(HandTracker(model_path))
            worker = stack.enter_context(PoseWorker(pose_model))
            hotkeys = stack.enter_context(GlobalHotKeys({MouseControl.GLOBAL_STOP: mouse.stop}))
            stack.callback(mouse.stop)
            smoother = PalmSmoother()
            gestures = GesturePreview()
            pose_tracker = LandmarkPoseTracker()
            tracking_grace = TrackingGrace()
            previous_frame_time = None
            frame_period = 0.0
            click_flash_until = 0.0
            click_marker = None
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            window_open = True
            while True:
                if not hotkeys.is_alive():
                    raise RuntimeError("Global stop hotkey listener stopped.")
                token = mouse.frame_token()
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera stopped returning frames.")
                now = monotonic()
                if previous_frame_time is not None:
                    elapsed = now - previous_frame_time
                    frame_period = 0.9 * frame_period + 0.1 * elapsed if frame_period else elapsed
                previous_frame_time = now
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                detection = tracker.detect(frame, now)
                buffered, expired = tracking_grace.update(detection is not None, now)
                if expired:
                    mouse.tracking_lost()
                    token = mouse.frame_token()
                    smoother.update(None)
                    pose_tracker.update(None)
                    worker.reset_context()
                    if detection is not None:
                        gestures.update(Pose.NO_HAND, None, now)
                if not buffered:
                    landmarks, world = detection if detection is not None else (None, None)
                    smoothed = None
                    center = None
                    image_points = landmarks[:, :2] * (1, height / width) if landmarks is not None else None
                    landmark_pose = pose_tracker.update(world, image_points, dragging=gestures.dragging)
                    scroll_center = None
                    if landmarks is not None:
                        smoothed = smoother.update(landmarks, now)
                        center = palm_center(image_points)
                        if landmark_pose is Pose.SCROLL:
                            scroll_center = image_points[[8, 12]].mean(axis=0)
                    previous_error = worker.error
                    prediction = worker.update(frame, landmarks, landmark_pose, now, crop_hand)
                    if worker.error is not None and previous_error is None:
                        print(f"ONNX inference failed: {worker.error}")
                    pose = combine_pose(landmark_pose, prediction)
                    mute_released = (
                        prediction is not None and prediction.confidence >= MIN_POSE_CONFIDENCE
                        and prediction.label != "dislike"
                    )
                    state = gestures.update(pose, center, now, mute_released=mute_released,
                                            landmark_pose=landmark_pose,
                                            pinch_releasing=pose_tracker.pinch_releasing,
                                            scroll_center=scroll_center)
                    if landmarks is not None:
                        if mouse.apply(token, state, landmark_pose, smoothed, now=now,
                                       approaching_pinch=pose_tracker.approaching_pinch):
                            click_flash_until = now + 0.22
                            midpoint = landmarks[[4, 8], :2].mean(axis=0)
                            click_marker = tuple(np.rint(midpoint * (width, height)).astype(int))
                left, top = round(mapping.padding * width), round(mapping.padding * height)
                right = min(width - 1, round((1 - mapping.padding) * width))
                bottom = min(height - 1, round((1 - mapping.padding) * height))
                cv2.rectangle(frame, (left, top), (right, bottom), TEAL, 1, cv2.LINE_AA)
                if detection is not None:
                    draw_hand(frame, landmarks, smoothed)
                click_flash = now < click_flash_until
                if click_flash:
                    cv2.circle(frame, click_marker, 19, (24, 32, 36), 5, cv2.LINE_AA)
                    cv2.circle(frame, click_marker, 19, (65, 245, 255), 2, cv2.LINE_AA)
                cv2.imshow(WINDOW, compose_preview(frame, landmark_pose, prediction, pose,
                                                    state, model_error=worker.error is not None,
                                                    armed=mouse.armed,
                                                    click_flash=click_flash,
                                                    fps=1 / frame_period if frame_period else 0.0))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    mouse.stop()
                    break
                if key == ord(" "):
                    mouse.toggle()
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
    parser.add_argument("--live", action="store_true", help="Start with Windows mouse control armed")
    args = parser.parse_args()
    try:
        run(args.camera, args.model, args.pose_model_dir, live=args.live)
    except (RuntimeError, OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Preview error: {error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
