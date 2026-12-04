from collections import deque
from dataclasses import dataclass
from enum import Enum
from math import dist

import numpy as np


class Pose(Enum):
    NO_HAND = "No hand"
    UNKNOWN = "Unknown"
    OPEN = "Open Palm"
    PINCH = "Pinch"
    HELP = "Four Fingers"
    FIST = "Fist"
    MUTE = "Thumbs Down"
    SCROLL = "Two-Finger Scroll"


class MouseEvent(Enum):
    CLICK = "Left Click"
    DRAG_START = "Drag Start"
    DROP = "Drop (Drag End)"
    STOP = "Emergency stop"


CONFIRMED_LABELS = {Pose.OPEN: "palm", Pose.FIST: "fist", Pose.HELP: "four"}
MIN_POSE_CONFIDENCE = 0.65
SUPPORTED_POSE_CONFIDENCE = 0.55
PINCH_ON = 0.43
PINCH_OFF = 0.58
CLICK_RELEASE = 0.48
PINCH_APPROACH = 0.52


def combine_pose(landmark_pose, prediction):
    if landmark_pose in (Pose.NO_HAND, Pose.PINCH, Pose.SCROLL):
        return landmark_pose
    if prediction is None:
        return Pose.UNKNOWN
    mute_confidence = (
        SUPPORTED_POSE_CONFIDENCE if landmark_pose is Pose.MUTE else MIN_POSE_CONFIDENCE
    )
    if prediction.label == "dislike" and prediction.confidence >= mute_confidence:
        return Pose.MUTE
    if (prediction.confidence < MIN_POSE_CONFIDENCE
            or prediction.label != CONFIRMED_LABELS.get(landmark_pose)):
        return Pose.UNKNOWN
    return landmark_pose


def palm_center(landmarks):
    return landmarks[[0, 5, 9, 13, 17], :2].mean(axis=0)


def joint_cosine(start, joint, end):
    first, second = start - joint, end - joint
    length = np.linalg.norm(first) * np.linalg.norm(second)
    return np.dot(first, second) / length if length > 1e-9 else 0.0


def thumb_is_outward(points, palm_length):
    tip, index, pinky = points[[4, 5, 17]]
    across = index - pinky
    palm_width = np.linalg.norm(across)
    if palm_width < 1e-6:
        return False

    # The pinky and index MCPs lie at 0 and 1 along the palm's lateral axis.
    side = np.dot(tip - pinky, across) / palm_width ** 2
    from_index = np.linalg.norm(tip - index) / palm_width
    from_pinky = np.linalg.norm(tip - pinky) / palm_width
    return (side > 1.20 and from_index > 0.28 and from_pinky > from_index
            and np.linalg.norm(tip - points[0]) > 0.85 * palm_length)


def normalized_pinch_distance(points, image_points=None):
    scale = np.linalg.norm(points[9] - points[0])
    if scale < 1e-6:
        return None
    gap = np.linalg.norm(points[4] - points[8]) / scale
    if image_points is not None:
        image_scale = np.linalg.norm(image_points[9] - image_points[0])
        if image_scale > 1e-6:
            projected = np.linalg.norm(image_points[4] - image_points[8]) / image_scale
            gap += 0.2 * np.clip(projected - gap, -0.15, 0.15)
    return gap


def classify(points, previous, pinch_distance, dragging):
    palm_axis = points[9] - points[0]
    scale = np.linalg.norm(palm_axis)
    if scale < 1e-6:
        return Pose.PINCH if previous is Pose.PINCH else Pose.UNKNOWN

    def distance(first, second):
        return np.linalg.norm(points[first] - points[second]) / scale

    if previous is Pose.PINCH and pinch_distance <= (PINCH_OFF if dragging else CLICK_RELEASE):
        return Pose.PINCH

    extended = []
    folded = []
    for base in (5, 9, 13, 17):
        proximal = joint_cosine(*points[[base, base + 1, base + 2]])
        distal = joint_cosine(*points[[base + 1, base + 2, base + 3]])
        reach = distance(0, base + 3) - distance(0, base + 1)
        extended.append(proximal < -0.8 and distal < -0.7 and reach > 0.12)
        folded.append(proximal > -0.55 and reach < 0.12)

    if all(folded):
        wrist_y, thumb_mcp_y, thumb_ip_y, thumb_tip_y = points[[0, 2, 3, 4], 1]
        if (thumb_tip_y - max(wrist_y, thumb_mcp_y) > 0.24 * scale
                and thumb_tip_y - thumb_ip_y > 0.12 * scale):
            return Pose.MUTE
        if distance(4, 9) < 0.80:
            return Pose.FIST
    # "Above" follows the wrist-to-middle-knuckle axis as the hand tilts.
    tip_offsets = (points[[8, 12, 16, 20]] - points[[6, 10, 14, 18]]) @ palm_axis / scale**2
    scroll_shape = min(tip_offsets[:2]) > 0.06 and max(tip_offsets[2:]) < 0
    if previous is Pose.SCROLL and scroll_shape:
        return Pose.SCROLL
    if pinch_distance < PINCH_ON:
        return Pose.PINCH
    if scroll_shape:
        return Pose.SCROLL
    if all(extended):
        return Pose.OPEN if thumb_is_outward(points, scale) else Pose.HELP
    return Pose.UNKNOWN


class LandmarkPoseTracker:
    def __init__(self):
        self.pose = Pose.NO_HAND
        self.pinch_releasing = False
        self.scroll_frames = 0
        self.approaching_pinch = False

    def update(self, points, image_points=None, *, dragging=False):
        if points is None:
            self.pose = Pose.NO_HAND
            self.pinch_releasing = False
            self.scroll_frames = 0
            self.approaching_pinch = False
            return self.pose

        gap = normalized_pinch_distance(points, image_points)
        self.approaching_pinch = gap is not None and gap < PINCH_APPROACH
        candidate = classify(points, self.pose, gap, dragging)
        self.scroll_frames = self.scroll_frames + 1 if candidate is Pose.SCROLL else 0
        if (dragging and self.pose is Pose.PINCH and candidate is not Pose.PINCH
                and not self.pinch_releasing):
            self.scroll_frames = 0
            self.pinch_releasing = True
            return self.pose
        self.pinch_releasing = False
        if candidate is Pose.SCROLL and self.scroll_frames < 3:
            candidate = Pose.UNKNOWN
        self.pose = candidate
        return self.pose


class ClickLookback:
    MAX_AGE = 0.120
    APPROACH_GAIN = 0.30
    PINCH_GAIN = 0.15
    RECOVERY_SECONDS = 0.070

    def __init__(self):
        self.positions = deque(maxlen=4)
        self.previous_target = None
        self.damped = None

    def clear(self):
        self.positions.clear()
        self.previous_target = self.damped = None

    def target(self, mapped, cursor, approaching):
        previous = self.previous_target
        self.previous_target = mapped
        if not approaching or previous is None or cursor is None:
            self.damped = None
            return mapped
        base = cursor if self.damped is None else self.damped
        self.damped = tuple(
            old + self.APPROACH_GAIN * (new - prior)
            for old, new, prior in zip(base, mapped, previous)
        )
        return tuple(round(value) for value in self.damped)

    def anchor(self, now, fallback):
        if len(self.positions) >= 2:
            time, position = self.positions[-2]
            if now <= time + self.MAX_AGE:
                return position
        return fallback

    @classmethod
    def pinch_target(cls, anchor, start_hand, hand):
        return tuple(round(point + cls.PINCH_GAIN * (current - start))
                     for point, start, current in zip(anchor, start_hand, hand))

    @classmethod
    def recovery_target(cls, click, release_hand, hand, elapsed):
        progress = max(0.0, min(1.0, elapsed / cls.RECOVERY_SECONDS))
        blend = progress * progress * (3.0 - 2.0 * progress)
        gain = 0.25 + 0.75 * blend
        # Fade the click-to-hand offset while restoring full motion sensitivity.
        return tuple(round(origin + gain * (current - start) + blend * (start - origin))
                     for origin, start, current in zip(click, release_hand, hand))


class TrackingGrace:
    SECONDS = 0.200

    def __init__(self):
        self.tracked = False
        self.missing_since = None

    def update(self, detected, now):
        """Return whether to buffer this frame and whether the gap just expired."""
        if self.tracked and not detected and self.missing_since is None:
            self.missing_since = now
        expired = (self.missing_since is not None
                   and now > self.missing_since + self.SECONDS)
        if detected or expired:
            self.missing_since = None
            self.tracked = detected
        return self.missing_since is not None, expired


@dataclass(frozen=True)
class PreviewState:
    action: str
    play_remaining: float
    stop_remaining: float
    mode: str = "Idle"
    scroll_delta: float = 0.0
    scroll_speed: float = 0.0
    help_visible: bool = False
    mouse_event: MouseEvent | None = None
    scroll_horizontal: bool = False
    pinch_started: bool = False


class GesturePreview:
    PLAY_SECONDS = 2.0
    STOP_SECONDS = 10.0
    STILL_RADIUS = 0.027  # Fraction of frame width.
    FEEDBACK_SECONDS = 0.8
    DRAG_HOLD_SECONDS = 0.35
    SCROLL_DEADZONE = 0.004
    SCROLL_EMA_ALPHA = 0.45
    HELP_HOLD_SECONDS = 0.65
    HELP_COOLDOWN = 1.2
    SWIPE_WINDOW = 0.50
    SWIPE_DISTANCE = 0.105
    SWIPE_AXIS_RATIO = 2.0
    SWIPE_DROPOUT_SECONDS = 0.15
    SWIPE_COOLDOWN = 0.9
    SWIPE_FEEDBACK_SECONDS = 0.6
    SWIPE_BLOCKING_POSES = (Pose.PINCH, Pose.SCROLL, Pose.FIST)

    def __init__(self):
        self.pose = Pose.NO_HAND
        self.pose_started = 0.0
        self.palm_anchor = None
        self.hold_triggered = False
        self.feedback = ""
        self.feedback_until = 0.0
        self.mute_latched = False
        self.help_latched = False
        self.help_visible = False
        self.help_hold = None
        self.help_ready_at = 0.0
        self.dragging = False
        self.scroll_anchor = None
        self.scroll_time = None
        self.scroll_direction = ""
        self.scroll_smoothed = None
        self.swipe_samples = deque()
        self.swipe_tracking_gap = False
        self.swipe_ready_at = 0.0
        self.swipe_feedback = ""
        self.swipe_feedback_until = 0.0

    def toggle_help(self, now):
        self.help_visible = not self.help_visible
        self.help_hold = None
        self.help_ready_at = now + self.HELP_COOLDOWN

    def update_help(self, pose, raw_pose, center, now):
        if raw_pose is not Pose.HELP:
            self.help_latched = False
        if pose is not Pose.HELP or self.help_latched:
            self.help_hold = None
            return ""
        if self.help_hold is None or dist(center, self.help_hold[1]) > self.STILL_RADIUS:
            self.help_hold = (now, center)
        if now >= self.help_ready_at and now >= self.help_hold[0] + self.HELP_HOLD_SECONDS:
            self.toggle_help(now)
            self.help_latched = True
            return "Open Help" if self.help_visible else "Close Help"
        return ""

    def detect_swipe(self, center, now):
        if now < self.swipe_ready_at:
            return ""
        while self.swipe_samples and now - self.swipe_samples[0][0] > self.SWIPE_WINDOW:
            self.swipe_samples.popleft()
        for _, (x, y) in self.swipe_samples:
            dx, dy = center[0] - x, center[1] - y
            if abs(dx) >= self.SWIPE_DISTANCE and abs(dx) >= self.SWIPE_AXIS_RATIO * abs(dy):
                self.swipe_samples.clear()
                self.swipe_ready_at = now + self.SWIPE_COOLDOWN
                return "Swipe Right" if dx > 0 else "Swipe Left"
        self.swipe_samples.append((now, center))
        return ""

    def update(self, pose: Pose, center: tuple[float, float] | None, now: float,
               *, mute_released=False, landmark_pose=None, pinch_releasing=False,
               scroll_center=None):
        play_remaining = self.PLAY_SECONDS
        stop_remaining = self.STOP_SECONDS
        action = "None"
        mode = "Idle"
        scroll_delta = scroll_speed = 0.0
        mouse_event = None
        scroll_horizontal = False
        pinch_started = pose is Pose.PINCH and self.pose is not Pose.PINCH
        raw_pose = pose if landmark_pose is None else landmark_pose
        event = self.update_help(pose, raw_pose, center, now)
        if mute_released or pose is Pose.NO_HAND:
            self.mute_latched = False
        if pose is Pose.MUTE and not self.mute_latched:
            event = "Mute / Unmute"
            self.mute_latched = True

        if pose is not self.pose:
            if self.pose is Pose.PINCH:
                if self.dragging and pose is Pose.NO_HAND:
                    event = "Drag Cancelled (Tracking Lost)"
                elif pose is not Pose.NO_HAND:
                    held = now >= self.pose_started + self.DRAG_HOLD_SECONDS
                    if self.dragging:
                        mouse_event = MouseEvent.DROP
                    elif not held:
                        mouse_event = MouseEvent.CLICK
                    if mouse_event is not None:
                        event = mouse_event.value
                self.dragging = False
            if pose in (Pose.PINCH, Pose.SCROLL):
                self.feedback_until = now
            self.scroll_anchor = None
            self.scroll_time = now if pose is Pose.SCROLL else None
            self.scroll_direction = ""
            self.scroll_smoothed = None
            self.pose_started = now
            self.palm_anchor = center
            self.hold_triggered = False
            self.pose = pose

        if pose is Pose.OPEN:
            action = "Move cursor"
            if dist(center, self.palm_anchor) > self.STILL_RADIUS:
                self.palm_anchor = center
                self.pose_started = now
                self.hold_triggered = False
                self.feedback_until = now
            play_remaining = max(0.0, self.PLAY_SECONDS - (now - self.pose_started))
            if play_remaining == 0 and not self.hold_triggered:
                event = "Play/Pause"
                self.hold_triggered = True
        elif pose is Pose.FIST:
            stop_remaining = max(0.0, self.STOP_SECONDS - (now - self.pose_started))
            if stop_remaining == 0 and not self.hold_triggered:
                mouse_event = MouseEvent.STOP
                event = mouse_event.value
                self.hold_triggered = True
        elif pose is Pose.PINCH:
            if (not pinch_releasing and not self.dragging
                    and now >= self.pose_started + self.DRAG_HOLD_SECONDS):
                self.dragging = True
                mouse_event = MouseEvent.DRAG_START
                event = mouse_event.value
            action = mode = "Dragging" if self.dragging else "Pinch Hold (Click/Drag)"
        elif pose is Pose.SCROLL:
            point = np.asarray(center if scroll_center is None else scroll_center)
            if self.scroll_smoothed is None:
                self.scroll_smoothed = point.copy()
                self.scroll_anchor = point.copy()
            else:
                self.scroll_smoothed += self.SCROLL_EMA_ALPHA * (point - self.scroll_smoothed)
            dx, dy = self.scroll_smoothed - self.scroll_anchor
            vertical = abs(dy) >= abs(dx)
            amount = dy if vertical else dx
            if abs(amount) > self.SCROLL_DEADZONE:
                if vertical:
                    direction = "Down" if dy > 0 else "Up"
                else:
                    direction = "Right" if dx > 0 else "Left"
                scroll_delta = amount - np.copysign(self.SCROLL_DEADZONE, amount)
                axis = 1 if vertical else 0
                self.scroll_anchor[axis] += scroll_delta
                self.scroll_anchor[1 - axis] = self.scroll_smoothed[1 - axis]
                scroll_speed = abs(scroll_delta) / max(now - self.scroll_time, 0.001)
                self.scroll_direction = direction
                scroll_horizontal = not vertical
                action = f"Scroll {self.scroll_direction}"
            self.scroll_time = now
            mode = f"Scrolling: {self.scroll_direction}" if scroll_delta else "Scroll ready"

        if center is None:
            self.swipe_tracking_gap = True
        if (self.swipe_tracking_gap and self.swipe_samples
                and now - self.swipe_samples[-1][0] > self.SWIPE_DROPOUT_SECONDS):
            self.swipe_samples.clear()
        if self.dragging or pose in self.SWIPE_BLOCKING_POSES or raw_pose in self.SWIPE_BLOCKING_POSES:
            self.swipe_samples.clear()
        elif center is not None:
            swipe = self.detect_swipe(center, now)
            if swipe:
                self.swipe_feedback = swipe
                self.swipe_feedback_until = now + self.SWIPE_FEEDBACK_SECONDS
        if center is not None:
            self.swipe_tracking_gap = False

        if pose is Pose.NO_HAND:
            self.feedback_until = now
        if event:
            self.feedback = event
            self.feedback_until = now + self.FEEDBACK_SECONDS
        if now < self.feedback_until:
            action = self.feedback
        if now < self.swipe_feedback_until:
            action = self.swipe_feedback
            if mode == "Idle":
                mode = action
        return PreviewState(action, play_remaining, stop_remaining, mode,
                            scroll_delta, scroll_speed, self.help_visible,
                            mouse_event, scroll_horizontal, pinch_started)
