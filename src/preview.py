import argparse
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .gesture_animator import DURATION, render_frame
from .live_events import LiveEventLog
from .rag_assistant import LiveRagAssistant
from .gestures import COMMAND_LABELS, GesturePreview, LandmarkPoseTracker, MouseEvent, Pose, palm_center
from .os_control import DesktopMapping, MouseControl
from .tracking import HandTracker


WINDOW = "Hand Gesture Preview"
PANEL_WIDTH = 360
PANEL_MIN_HEIGHT = 550
HELP_WIDTH = 585
HELP_HEIGHT = 660
DEMO_QUESTIONS = (
    "Why did my drag drop?",
    "How do I adjust volume and mute?",
    "How does emergency stop work?",
)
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


class HelpAssistantPanel:
    def __init__(self, assistant):
        self.assistant = assistant
        self.editing = False
        self.draft = ""
        self.question = ""
        self.pending = None
        self.response = None
        self.error = ""
        self.animation_started = None
        self.final_frame = None

    def submit(self, question):
        if self.pending is not None:
            return
        self.pending = self.assistant.ask_async(question)
        self.question = question
        self.response = None
        self.error = self.draft = ""
        self.editing = False

    def replay(self, now):
        self.animation_started = now
        self.final_frame = None

    def handle_key(self, key, now):
        if key == 9:
            if self.response and self.response.gesture_demo_id:
                self.replay(now)
            return True
        if key in (10, 13):
            if self.pending is None:
                if self.editing and self.draft.strip():
                    self.submit(self.draft.strip())
                else:
                    self.editing = not self.editing
            return True
        if self.editing:
            if key in (8, 127):
                self.draft = self.draft[:-1]
            elif 32 <= key <= 126 and len(self.draft) < 180:
                self.draft += chr(key)
            return True
        if ord("1") <= key <= ord("3"):
            self.submit(DEMO_QUESTIONS[key - ord("1")])
            return True
        return False

    def draw(self, panel, now, armed):
        if self.pending is not None and self.pending.done():
            try:
                self.response = self.pending.result()
            except (ImportError, OSError, ValueError):
                self.error = "Help could not load. Check the knowledge files and dependencies."
            else:
                self.replay(now)
            finally:
                self.pending = None

        def label(value, x, y, scale=0.48, color=TEXT, weight=1):
            cv2.putText(panel, value, (x, y), FONT, scale, color, weight, cv2.LINE_AA)

        def wrap(value, y, scale, color):
            for paragraph in value.split("\n\n"):
                line = ""
                for word in paragraph.split():
                    candidate = f"{line} {word}".strip()
                    if line and cv2.getTextSize(candidate, FONT, scale, 1)[0][0] > HELP_WIDTH - 48:
                        label(line, 24, y, scale, color)
                        y += 17
                        line = word
                    else:
                        line = candidate
                label(line, 24, y, scale, color)
                y += 20
            return y

        label("Live RAG Assistant", 24, 38, 0.80, TEAL, 2)
        label("ARMED" if armed else "DISARMED", 466, 36, color=TEAL)
        label("1  Drag drop     2  Volume and mute     3  Emergency stop", 24, 66, color=MUTED)
        cv2.rectangle(panel, (24, 79), (HELP_WIDTH - 24, 114), TEAL if self.editing else MUTED, 1)
        prompt = self.draft + "|" if self.editing else self.question or "Press Enter to type a question"
        while cv2.getTextSize(prompt, FONT, 0.50, 1)[0][0] > HELP_WIDTH - 64:
            prompt = prompt[1:]
        label(prompt, 32, 101, 0.50)
        label("Enter / Backspace    Tab: replay    Esc / Ctrl+Alt+S: stop", 24, 137, 0.46, MUTED)

        if self.response:
            y = wrap(self.response.answer, 169, 0.48, TEXT)
            for citation in self.response.citations:
                y = wrap(citation, y, 0.44, TEAL)
            if self.response.gesture_demo_id:
                elapsed = now - self.animation_started
                demo = self.final_frame
                if demo is None:
                    demo = render_frame(self.response.gesture_demo_id, elapsed)
                    if elapsed >= DURATION:
                        self.final_frame = demo
                y = panel.shape[0] - demo.shape[0] - 16
                x = (HELP_WIDTH - demo.shape[1]) // 2
                panel[y:y + demo.shape[0], x:x + demo.shape[1]] = demo
        elif self.pending:
            label("Searching the guide and recent events...", 24, 169, color=TEAL)
        elif self.error:
            wrap(self.error, 169, 0.48, TEXT)


def compose_preview(frame, pose, state,
                    *, armed=False, fps=0.0, click_flash="", assistant=None, now=0.0):
    height, width = frame.shape[:2]
    show_assistant = state.help_visible and assistant is not None
    canvas_height = max(height, HELP_HEIGHT if show_assistant else PANEL_MIN_HEIGHT)
    hud_end = width + (HELP_WIDTH if show_assistant else PANEL_WIDTH)
    canvas = np.full((canvas_height, hud_end, 3), (27, 24, 21), dtype=np.uint8)
    top = (canvas_height - height) // 2
    canvas[top:top + height, :width] = frame
    if state.help_visible:
        draw_cheat_sheet(canvas[top:top + height, :width])
    panel = canvas[:, width:hud_end]
    if show_assistant:
        assistant.draw(panel, now, armed)
        return canvas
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
    events = LiveEventLog()
    mouse = MouseControl(Controller(), Button.left, mapping, live=live,
                         keyboard=KeyboardController(), keys=Key, right_button=Button.right,
                         event_log=events)
    if live:
        events.record("mode_armed", "The preview started with --live.")
    camera = cv2.VideoCapture(camera_index)
    window_open = False
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}. Check camera access or use --camera.")
        with ExitStack() as stack:
            tracker = stack.enter_context(HandTracker(model_path))
            assistant = HelpAssistantPanel(stack.enter_context(LiveRagAssistant(events)))
            hotkeys = stack.enter_context(GlobalHotKeys({
                MouseControl.GLOBAL_STOP: lambda: mouse.stop(global_hotkey=True),
            }))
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
                help_was_visible = gestures.help_visible
                state = gestures.update(pose, center, now, armed=mouse.armed,
                                        scroll_center=scroll_center, fingertip=fingertip,
                                        right_released=pose_tracker.right_released)
                click = mouse.apply(token, state, pose, camera_center, now=now)
                if state.help_visible and not help_was_visible:
                    events.record("help_opened", "The four-finger hold opened Help.")
                if not state.help_visible:
                    assistant.editing = False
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
                                                    armed=mouse.armed, assistant=assistant, now=now,
                                                    click_flash=click_label if click_flash else "",
                                                    fps=1 / frame_period if frame_period else 0.0))
                key = cv2.waitKey(1) & 0xFF
                typing = state.help_visible and assistant.editing
                if (key == 27 or (not typing and key in (ord("q"), ord("Q")))
                        or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                    mouse.stop()
                    break
                if state.help_visible and assistant.handle_key(key, now):
                    continue
                if key == ord(" "):
                    mouse.toggle()
                    gestures.reset_input()
                help_feedback = handle_help_key(key, gestures, now)
                if help_feedback and gestures.help_visible:
                    events.record("help_opened", "The H key opened Help.")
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
