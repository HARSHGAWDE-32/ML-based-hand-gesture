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


CONFIRMED_LABELS = {Pose.OPEN: "palm", Pose.FIST: "fist"}
MIN_POSE_CONFIDENCE = 0.65
SUPPORTED_POSE_CONFIDENCE = 0.55
PINCH_ON = 0.23
PINCH_OFF = 1.35 * PINCH_ON


def combine_pose(landmark_pose, prediction):
    if landmark_pose in (Pose.NO_HAND, Pose.PINCH, Pose.SCROLL):
        return landmark_pose
    if landmark_pose is Pose.HELP and (
        prediction is None or prediction.confidence < MIN_POSE_CONFIDENCE
        or prediction.label not in CONFIRMED_LABELS.values()
    ):
        return Pose.HELP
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


def classify(points, previous):
    scale = np.linalg.norm(points[0] - points[9])
    if scale < 1e-6:
        return Pose.UNKNOWN

    def distance(first, second):
        return np.linalg.norm(points[first] - points[second]) / scale

    extended = []
    folded = []
    for base in (5, 9, 13, 17):
        proximal = joint_cosine(*points[[base, base + 1, base + 2]])
        distal = joint_cosine(*points[[base + 1, base + 2, base + 3]])
        reach = distance(0, base + 3) - distance(0, base + 1)
        extended.append(proximal < -0.8 and distal < -0.7 and reach > 0.12)
        folded.append(proximal > -0.55 and reach < 0.12)

    if previous is Pose.PINCH and distance(4, 8) < PINCH_OFF:
        return Pose.PINCH
    if all(folded):
        wrist_y, thumb_mcp_y, thumb_ip_y, thumb_tip_y = points[[0, 2, 3, 4], 1]
        if (thumb_tip_y - max(wrist_y, thumb_mcp_y) > 0.24 * scale
                and thumb_tip_y - thumb_ip_y > 0.12 * scale):
            return Pose.MUTE
        if distance(4, 9) < 0.80:
            return Pose.FIST
    if all(extended):
        return Pose.OPEN if thumb_is_outward(points, scale) else Pose.HELP
    if distance(4, 8) < PINCH_ON:
        return Pose.PINCH
    if (extended[:2] == [True, True] and all(folded[2:])
            and distance(8, 12) <= distance(5, 9) + 0.22
            and not thumb_is_outward(points, scale)):
        return Pose.SCROLL
    return Pose.UNKNOWN


class LandmarkPoseTracker:
    def __init__(self):
        self.pose = Pose.NO_HAND
        self.pinch_releasing = False

    def update(self, points):
        if points is None:
            self.pose = Pose.NO_HAND
            self.pinch_releasing = False
            return self.pose

        candidate = classify(points, self.pose)
        if self.pose is Pose.PINCH and candidate is not Pose.PINCH and not self.pinch_releasing:
            self.pinch_releasing = True
            return self.pose
        self.pinch_releasing = False
        self.pose = candidate
        return self.pose


@dataclass(frozen=True)
class PreviewState:
    action: str
    play_remaining: float
    stop_remaining: float
    mode: str = "Idle"
    scroll_delta: float = 0.0
    scroll_speed: float = 0.0
    help_visible: bool = False


class GesturePreview:
    PLAY_SECONDS = 2.0
    STOP_SECONDS = 10.0
    STILL_RADIUS = 0.027  # Fraction of frame width.
    FEEDBACK_SECONDS = 0.8
    DRAG_HOLD_SECONDS = 0.35
    DRAG_DISTANCE = 0.035
    SCROLL_DEADZONE = 0.020
    SCROLL_STEP = 0.003
    SCROLL_QUIET_DISTANCE = 0.001
    SCROLL_EMA_ALPHA = 0.30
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
        self.pinch_release = None
        self.scroll_anchor = None
        self.scroll_time = None
        self.scroll_direction = ""
        self.scroll_velocity = 0.0
        self.scroll_previous_center = None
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
               *, mute_released=False, landmark_pose=None, pinch_releasing=False):
        play_remaining = self.PLAY_SECONDS
        stop_remaining = self.STOP_SECONDS
        action = "None"
        mode = "Idle"
        scroll_delta = scroll_speed = 0.0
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
                    released_at, release_center = self.pinch_release or (now, center)
                    moved = dist(release_center, self.palm_anchor) >= self.DRAG_DISTANCE
                    held = released_at >= self.pose_started + self.DRAG_HOLD_SECONDS
                    event = "Drop (Drag End)" if self.dragging or moved or held else "Left Click"
                self.dragging = False
                self.pinch_release = None
            if pose in (Pose.PINCH, Pose.SCROLL):
                self.feedback_until = now
            self.scroll_anchor = center if pose is Pose.SCROLL else None
            self.scroll_time = now if pose is Pose.SCROLL else None
            self.scroll_direction = ""
            self.scroll_velocity = 0.0
            self.scroll_previous_center = None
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
                event = "Emergency stop"
                self.hold_triggered = True
        elif pose is Pose.PINCH:
            self.pinch_release = (now, center) if pinch_releasing else None
            if not pinch_releasing and not self.dragging and (
                now - self.pose_started >= self.DRAG_HOLD_SECONDS
                or dist(center, self.palm_anchor) >= self.DRAG_DISTANCE
            ):
                self.dragging = True
                event = "Drag Start"
            action = "Dragging" if self.dragging else "Left Click on release"
            mode = "Dragging" if self.dragging else "Pinching"
        elif pose is Pose.SCROLL:
            paused = (self.scroll_previous_center is not None
                      and dist(self.scroll_previous_center, center) < self.SCROLL_QUIET_DISTANCE)
            self.scroll_previous_center = center
            if paused:
                self.scroll_velocity = 0.0
                if self.scroll_direction:
                    self.scroll_anchor, self.scroll_time = center, now
            dx = center[0] - self.scroll_anchor[0]
            dy = center[1] - self.scroll_anchor[1]
            vertical = abs(dy) >= abs(dx)
            amount = dy if vertical else dx
            threshold = self.SCROLL_STEP if self.scroll_direction else self.SCROLL_DEADZONE
            if not paused and abs(amount) >= threshold:
                if vertical:
                    direction = "Down" if dy > 0 else "Up"
                else:
                    direction = "Right" if dx > 0 else "Left"
                if direction != self.scroll_direction:
                    self.scroll_velocity = 0.0
                dt = max(now - self.scroll_time, 0.001)
                velocity = amount / dt
                self.scroll_velocity += self.SCROLL_EMA_ALPHA * (velocity - self.scroll_velocity)
                self.scroll_direction = direction
                scroll_delta = self.scroll_velocity * dt
                scroll_speed = abs(self.scroll_velocity)
                self.scroll_anchor, self.scroll_time = center, now
                action = f"Scroll {self.scroll_direction}"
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
                            scroll_delta, scroll_speed, self.help_visible)
