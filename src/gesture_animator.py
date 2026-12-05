from math import sin, pi

import cv2
import numpy as np


DURATION = 3.5
BACKGROUND = (40, 34, 28)
BONE = (193, 214, 85)
JOINT = (232, 243, 211)
ACCENT = (92, 181, 255)
OPEN = np.array([
    [(84, 112), (67, 103), (54, 88), (46, 77)],
    [(83, 88), (77, 65), (73, 44), (71, 29)],
    [(96, 84), (95, 59), (95, 39), (95, 23)],
    [(109, 87), (112, 64), (115, 46), (117, 33)],
    [(121, 94), (128, 77), (132, 63), (135, 51)],
], dtype=float)
CLOSED = np.array([
    [(84, 112), (75, 100), (85, 94), (98, 97)],
    [(83, 88), (80, 76), (87, 78), (88, 91)],
    [(96, 84), (94, 71), (101, 75), (101, 88)],
    [(109, 87), (109, 74), (115, 78), (114, 91)],
    [(121, 94), (122, 83), (128, 86), (125, 98)],
], dtype=float)
LABELS = {
    "open_palm": "Open palm - move the cursor",
    "left_click": "Thumb + index - quick pinch",
    "drag_drop": "Thumb + index - pinch, hold, move, release",
    "right_click": "Thumb + middle - quick pinch",
    "two_finger_scroll": "Two-finger V - move to scroll",
    "volume_l_shape": "L-shape - move up or down",
    "thumbs_down_mute": "Thumbs down - hold 0.50 s",
    "play_pause_palm": "Steady palm - hold 2.0 s",
    "four_finger_help": "Four fingers - hold 0.45 s",
    "emergency_fist": "Closed fist - hold 2.5 s",
}


def _progress(time, start, duration):
    return min(1.0, max(0.0, (time - start) / duration))


def render_frame(demo_id: str, elapsed: float) -> np.ndarray:
    """Render one 360x174 frame. Elapsed times outside the demo clamp to its endpoints."""
    label = LABELS[demo_id]
    time = min(DURATION, max(0.0, elapsed))
    frame = np.full((174, 360, 3), BACKGROUND, np.uint8)
    fingers = OPEN.copy()
    wrist = np.array([103.0, 128.0])
    offset = np.array([64.0, 0.0])
    hold_start, hold_length = 0.30, 0.0
    stage = ""

    if demo_id in ("left_click", "right_click", "drag_drop"):
        drag = demo_id == "drag_drop"
        finger = 2 if demo_id == "right_click" else 1
        contact = np.array([68, 72]) if finger == 1 else np.array([84, 67])
        release = 2.75 if drag else 1.10
        close = _progress(time, 0.94, 0.16) * (1 - _progress(time, release, 0.18))
        for index in (0, finger):
            fingers[index, -1] += close * (contact - fingers[index, -1])
        fingers[0, -2] += close * np.array([4, -7])
        if drag:
            hold_start, hold_length = 1.10, 0.35
            offset[0] += 108 * _progress(time, 1.45, 1.30)
            if 1.45 <= time < release:
                cv2.arrowedLine(frame, (194, 135), (305, 135), ACCENT, 2, cv2.LINE_AA)
            stage = ("Pinch" if time < hold_start else "Hold 0.35 s" if time < 1.45
                     else "Move while pinched" if time < release else "Release to drop")
        elif release <= time < release + 0.4:
            cv2.circle(frame, tuple(np.rint(contact + offset).astype(int)), 15, ACCENT, 2,
                       cv2.LINE_AA)
            stage = "Click"
    elif demo_id == "open_palm":
        offset += (90 * _progress(time, 0.35, 2.6), 9 * sin(time * pi))
        cv2.arrowedLine(frame, (185, 133), (293, 133), ACCENT, 2, cv2.LINE_AA)
    elif demo_id in ("two_finger_scroll", "volume_l_shape"):
        volume = demo_id == "volume_l_shape"
        fingers[2 if volume else 3:] = CLOSED[2 if volume else 3:]
        if volume:
            fingers[0] = [(84, 112), (67, 101), (50, 99), (33, 99)]
        else:
            fingers[1, 1:, 0] -= (4, 9, 15)
            fingers[2, 1:, 0] += (3, 7, 11)
        phase = sin((time - 0.35) * pi / 1.55)
        offset[1] = -12 * phase
        up = phase >= 0
        start, end = ((275, 105), (275, 45)) if up else ((275, 45), (275, 105))
        cv2.arrowedLine(frame, start, end, ACCENT, 2, cv2.LINE_AA)
        if volume:
            level = round(3 + 2 * phase)
            for bar in range(5):
                x = 290 + 9 * bar
                cv2.rectangle(frame, (x, 107 - 7 * (bar + 1)), (x + 5, 107),
                              BONE if bar < level else (78, 73, 63), -1)
    elif demo_id == "emergency_fist":
        fingers += (CLOSED - OPEN) * _progress(time, 0, hold_start)
        hold_length = 2.5
        stage = "Hold fist" if time < 2.8 else "Controls stopped"
    elif demo_id == "thumbs_down_mute":
        fingers = CLOSED.copy()
        fingers[0] = [(84, 112), (68, 96), (60, 79), (57, 57)]
        fingers = wrist + (fingers - wrist) * (-1, -1)
        wrist[1] = 35
        fingers[:, :, 1] -= 93
        hold_length = 0.50
        stage = "Mute toggled" if time >= 0.8 else "Hold"
    elif demo_id == "four_finger_help":
        fingers[0] = CLOSED[0]
        hold_length = 0.45
        stage = "Help toggled" if time >= 0.75 else "Hold"
    else:
        hold_length = 2.0
        stage = "Play/Pause" if time >= 2.3 else "Keep palm steady"

    def point(value):
        return tuple(np.rint(value + offset).astype(int))

    for start, end in zip(fingers, fingers[1:]):
        cv2.line(frame, point(start[0]), point(end[0]), BONE, 2, cv2.LINE_AA)
    for finger in fingers:
        cv2.line(frame, point(wrist), point(finger[0]), BONE, 2, cv2.LINE_AA)
        for start, end in zip(finger, finger[1:]):
            cv2.line(frame, point(start), point(end), BONE, 2, cv2.LINE_AA)
        for joint in finger:
            cv2.circle(frame, point(joint), 3, JOINT, -1, cv2.LINE_AA)
    cv2.circle(frame, point(wrist), 4, JOINT, -1, cv2.LINE_AA)

    if hold_length:
        progress = _progress(time, hold_start, hold_length)
        cv2.circle(frame, (279, 72), 20, (81, 75, 63), 2, cv2.LINE_AA)
        cv2.ellipse(frame, (279, 72), (20, 20), -90, 0, progress * 360, ACCENT, 3,
                    cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, label, (12, 151), font, 0.47, JOINT, 1, cv2.LINE_AA)
    cv2.putText(frame, stage, (12, 168), font, 0.42, ACCENT, 1, cv2.LINE_AA)
    return frame
