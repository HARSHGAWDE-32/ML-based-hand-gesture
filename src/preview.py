import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .gestures import COMMAND_LABELS, GesturePreview, LandmarkPoseTracker, MouseEvent, Pose, palm_center
from .os_control import DesktopMapping, MouseControl
from .tracking import HandTracker


WINDOW = "Hand Gesture Preview"
PANEL_WIDTH = 360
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
HELP_SECTIONS = (
    ("Mouse controls (when armed)", (
        "Open Hand = Move Cursor",
        "Thumb + Index Quick Pinch = Left Click",
        "Thumb + Index Hold (0.35s) = Drag & Drop",
        "Two-Finger V = Scroll",
        "Thumb + Middle Pinch = Right Click",
    )),
    ("Media & UI", (
        "Steady Open Palm (2s) = Play/Pause (armed)",
        "Thumbs Down (0.50s) = Mute (armed)",
        "L-Shape Up / Down = Volume Up / Down",
        "Four Fingers, Thumb Tucked (0.45s) / H = Toggle Help",
    )),
    ("Safety controls", (
        "Space = Arm / Disarm",
        "Esc / Ctrl+Alt+S = Immediate Stop",
        "Closed Fist (2.5s) = Emergency Stop",
    )),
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


def draw_cheat_sheet(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, width / 535, height / 485)
    card_width, card_height = round(503 * scale), round(455 * scale)
    x, y = (width - card_width) // 2, (height - card_height) // 2
    card = frame[y:y + card_height, x:x + card_width]
    shade = np.full_like(card, (36, 32, 26))
    card[:] = cv2.addWeighted(card, 0.20, shade, 0.80, 0)
    cv2.putText(card, "Gesture & Hotkey Cheat Sheet", (round(20 * scale), round(34 * scale)),
                FONT, 0.78 * scale, TEXT, 2 if scale >= 0.75 else 1, cv2.LINE_AA)
    line_y = 66
    for heading, rows in HELP_SECTIONS:
        cv2.putText(card, heading, (round(20 * scale), round(line_y * scale)),
                    FONT, 0.58 * scale, TEAL, 1, cv2.LINE_AA)
        for row in rows:
            line_y += 22
            cv2.putText(card, row, (round(20 * scale), round(line_y * scale)),
                        FONT, 0.52 * scale, TEXT, 1, cv2.LINE_AA)
        line_y += 36


def handle_help_key(key, gestures, now):
    if key in (ord("h"), ord("H")):
        return gestures.toggle_help(now)
    return None


def compose_preview(frame, pose, state,
                    *, armed=False, fps=0.0, click_flash=""):
    height, width = frame.shape[:2]
    canvas_height = max(height, PANEL_MIN_HEIGHT)
    hud_end = width + PANEL_WIDTH
    canvas = np.full((canvas_height, hud_end, 3), (27, 24, 21), dtype=np.uint8)
    top = (canvas_height - height) // 2
    canvas[top:top + height, :width] = frame
    if state.help_visible:
        draw_cheat_sheet(canvas[top:top + height, :width])
    panel = canvas[:, width:hud_end]
    cv2.line(panel, (0, 0), (0, canvas_height - 1), (71, 65, 56))
    cv2.putText(panel, "Gesture preview", (24, 39), FONT, 0.81, TEXT, 2, cv2.LINE_AA)
    fps_label = f"{fps:4.1f} FPS"
    fps_width = cv2.getTextSize(fps_label, FONT, 0.55, 1)[0][0]
    cv2.putText(panel, fps_label, (PANEL_WIDTH - 24 - fps_width, 39),
                FONT, 0.55, TEAL, 1, cv2.LINE_AA)
    cv2.line(panel, (24, 55), (PANEL_WIDTH - 24, 55), (61, 56, 49))
    action = "Click gesture" if state.action == MouseEvent.CLICK.value else state.action
    if click_flash and not action.startswith(("Media:", "Audio:", "Help Overlay:")):
        action = click_flash
    rows = (
        ("Landmark pose", pose.value, TEXT),
        ("Gesture action", action, TEAL),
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
    if state.command_label:
        duration = next(seconds for command, seconds in GesturePreview.COMMAND_HOLDS.items()
                        if COMMAND_LABELS[command] == state.command_label)
        draw_timer(panel, f"{state.command_label} Hold", 357, state.command_remaining,
                   duration, TEAL)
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
    return canvas


def run(camera_index, model_path, *, live=False):
    if not model_path.is_file():
        raise RuntimeError(f"Model file missing: {model_path}. See README.md for the download command.")
    try:
        from pynput.keyboard import Controller as KeyboardController, GlobalHotKeys, Key
        from pynput.mouse import Button, Controller
    except ModuleNotFoundError as error:
        if error.name != "pynput":
            raise
        raise RuntimeError("Install pynput with pip install -r requirements.txt.") from error

    mapping = DesktopMapping.windows()
    mouse = MouseControl(Controller(), Button.left, mapping, live=live,
                         keyboard=KeyboardController(), keys=Key, right_button=Button.right)
    camera = cv2.VideoCapture(camera_index)
    window_open = False
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}. Check camera access or use --camera.")
        with ExitStack() as stack:
            tracker = stack.enter_context(HandTracker(model_path))
            hotkeys = stack.enter_context(GlobalHotKeys({MouseControl.GLOBAL_STOP: mouse.stop}))
            stack.callback(mouse.stop)
            gestures = GesturePreview()
            pose_tracker = LandmarkPoseTracker()
            previous_frame_time = None
            frame_period = 0.0
            click_flash_until = 0.0
            click_marker = None
            click_label = ""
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
                landmarks, world = detection if detection is not None else (None, None)
                center = scroll_center = fingertip = camera_center = None
                image_points = landmarks[:, :2] * (1, height / width) if landmarks is not None else None
                pose = pose_tracker.update(world, image_points)
                if pose is not Pose.NO_HAND:
                    camera_center = palm_center(landmarks)
                    center = (camera_center[0], camera_center[1] * height / width)
                    if pose is Pose.SCROLL:
                        scroll_center = (image_points[8] + image_points[12]) * 0.5
                    elif pose is Pose.L_SHAPE:
                        fingertip = image_points[8]
                state = gestures.update(pose, center, now, armed=mouse.armed,
                                        scroll_center=scroll_center, fingertip=fingertip,
                                        right_released=pose_tracker.right_released)
                click = mouse.apply(token, state, pose, camera_center, now=now)
                if click in (MouseEvent.CLICK, MouseEvent.RIGHT_CLICK):
                    click_flash_until = now + 0.22
                    right_click = click is MouseEvent.RIGHT_CLICK
                    click_label = MouseEvent.RIGHT_CLICK.value if right_click else "Left Click!"
                    midpoint = (landmarks[4, :2] + landmarks[12 if right_click else 8, :2]) * 0.5
                    click_marker = tuple(np.rint(midpoint * (width, height)).astype(int))
                x_min, y_min, x_max, y_max = mapping.camera_bounds
                left, top = round(x_min * width), round(y_min * height)
                right = min(width - 1, round(x_max * width))
                bottom = min(height - 1, round(y_max * height))
                cv2.rectangle(frame, (left, top), (right, bottom), TEAL, 1, cv2.LINE_AA)
                if camera_center is not None:
                    draw_hand(frame, landmarks, camera_center)
                click_flash = now < click_flash_until
                if click_flash:
                    cv2.circle(frame, click_marker, 19, (24, 32, 36), 5, cv2.LINE_AA)
                    color = (245, 130, 235) if click_label == MouseEvent.RIGHT_CLICK.value else (65, 245, 255)
                    cv2.circle(frame, click_marker, 19, color, 2, cv2.LINE_AA)
                cv2.imshow(WINDOW, compose_preview(frame, pose, state,
                                                    armed=mouse.armed,
                                                    click_flash=click_label if click_flash else "",
                                                    fps=1 / frame_period if frame_period else 0.0))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    mouse.stop()
                    break
                if key == ord(" "):
                    mouse.toggle()
                    gestures.reset_input()
                help_feedback = handle_help_key(key, gestures, now)
                if help_feedback:
                    state = replace(state, action=help_feedback, help_visible=gestures.help_visible)
    finally:
        camera.release()
        if window_open:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Preview hand gestures with a webcam.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="MediaPipe Hand Landmarker model")
    parser.add_argument("--live", action="store_true", help="Start with Windows mouse control armed")
    args = parser.parse_args()
    try:
        run(args.camera, args.model, live=args.live)
    except (RuntimeError, OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Preview error: {error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
