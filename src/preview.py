import argparse
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .gestures import GesturePreview, Pose, classify, palm_center
from .tracking import HandTracker, PalmSmoother


WINDOW = "Hand Gesture Preview"
PANEL_WIDTH = 360
PANEL_MIN_HEIGHT = 360
FONT = cv2.FONT_HERSHEY_SIMPLEX
TEAL = (193, 214, 85)
TEXT = (245, 245, 240)
MUTED = (171, 167, 156)
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
HAND_CHAINS = (
    (0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
    (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0),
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


def compose_preview(frame, pose, state):
    height, width = frame.shape[:2]
    canvas_height = max(height, PANEL_MIN_HEIGHT)
    canvas = np.full((canvas_height, width + PANEL_WIDTH, 3), (27, 24, 21), dtype=np.uint8)
    top = (canvas_height - height) // 2
    canvas[top:top + height, :width] = frame
    panel = canvas[:, width:].copy()
    cv2.line(panel, (0, 0), (0, canvas_height - 1), (71, 65, 56))
    cv2.putText(panel, "Gesture preview", (24, 39), FONT, 0.81, TEXT, 2, cv2.LINE_AA)
    cv2.line(panel, (24, 55), (PANEL_WIDTH - 24, 55), (61, 56, 49))
    cv2.putText(panel, "Recognized pose", (24, 83), FONT, 0.48, MUTED, 1, cv2.LINE_AA)
    cv2.putText(panel, pose.value, (24, 111), FONT, 0.74, TEXT, 2, cv2.LINE_AA)
    cv2.putText(panel, "Would trigger", (24, 144), FONT, 0.48, MUTED, 1, cv2.LINE_AA)
    cv2.putText(panel, state.action, (24, 173), FONT, 0.68, TEAL, 2, cv2.LINE_AA)
    draw_timer(panel, "Play/Pause hold", 218, state.play_remaining,
               GesturePreview.PLAY_SECONDS, TEAL)
    draw_timer(panel, "Emergency Stop hold", 274, state.stop_remaining,
               GesturePreview.STOP_SECONDS, (102, 166, 252))
    footer = canvas_height - 20
    cv2.line(panel, (24, footer - 20), (PANEL_WIDTH - 24, footer - 20), (61, 56, 49))
    cv2.putText(panel, "Esc / Q to exit", (24, footer), FONT, 0.48, MUTED, 1, cv2.LINE_AA)
    canvas[:, width:] = panel
    return canvas


def run(camera_index, model_path):
    if not model_path.is_file():
        raise RuntimeError(f"Model file missing: {model_path}. See README.md for the download command.")
    camera = cv2.VideoCapture(camera_index)
    window_open = False
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}. Check camera access or use --camera.")
        with HandTracker(model_path) as tracker:
            smoother = PalmSmoother()
            gestures = GesturePreview()
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            window_open = True
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera stopped returning frames.")
                now = monotonic()
                frame = cv2.flip(frame, 1)
                detection = tracker.detect(frame, now)
                pose, center = Pose.NO_HAND, None
                if detection is None:
                    smoother.update(None)
                else:
                    landmarks, world = detection
                    pose = classify(world, gestures.pose)
                    x, y = palm_center(landmarks)
                    height, width = frame.shape[:2]
                    center = (x, y * height / width)
                    draw_hand(frame, landmarks, smoother.update(landmarks))
                state = gestures.update(pose, center, now)
                cv2.imshow(WINDOW, compose_preview(frame, pose, state))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        camera.release()
        if window_open:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Preview hand gestures with a webcam.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="MediaPipe Hand Landmarker model")
    args = parser.parse_args()
    try:
        run(args.camera, args.model)
    except (RuntimeError, OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Preview error: {error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
