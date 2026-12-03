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


CONFIRMED_LABELS = {Pose.OPEN: "palm", Pose.FIST: "fist"}
MIN_POSE_CONFIDENCE = 0.65
SUPPORTED_POSE_CONFIDENCE = 0.55


def combine_pose(landmark_pose, prediction):
    if landmark_pose in (Pose.NO_HAND, Pose.PINCH):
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


def extended_finger_pose(points, palm_length):
    tip, index, pinky = points[[4, 5, 17]]
    across = index - pinky
    palm_width = np.linalg.norm(across)
    if palm_width < 1e-6:
        return Pose.HELP

    # The pinky and index MCPs lie at 0 and 1 along the palm's lateral axis.
    side = np.dot(tip - pinky, across) / palm_width ** 2
    from_index = np.linalg.norm(tip - index) / palm_width
    from_pinky = np.linalg.norm(tip - pinky) / palm_width
    if side > 1.20 and from_index > 0.28 and from_pinky > from_index:
        if np.linalg.norm(tip - points[0]) > 0.85 * palm_length:
            return Pose.OPEN

    return Pose.HELP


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

    pinch_limit = 0.32 if previous is Pose.PINCH else 0.23
    if all(folded):
        wrist_y, thumb_mcp_y, thumb_ip_y, thumb_tip_y = points[[0, 2, 3, 4], 1]
        if (thumb_tip_y - max(wrist_y, thumb_mcp_y) > 0.24 * scale
                and thumb_tip_y - thumb_ip_y > 0.12 * scale):
            return Pose.MUTE
        if distance(4, 9) < 0.80:
            return Pose.FIST
    if all(extended):
        return extended_finger_pose(points, scale)
    if distance(4, 8) < pinch_limit:
        return Pose.PINCH
    return Pose.UNKNOWN


@dataclass(frozen=True)
class PreviewState:
    action: str
    play_remaining: float
    stop_remaining: float


class GesturePreview:
    PLAY_SECONDS = 2.0
    STOP_SECONDS = 10.0
    STILL_RADIUS = 0.027  # Fraction of frame width.
    FEEDBACK_SECONDS = 0.8

    def __init__(self):
        self.pose = Pose.NO_HAND
        self.pose_started = 0.0
        self.palm_anchor = None
        self.hold_triggered = False
        self.feedback = ""
        self.feedback_until = 0.0
        self.mute_latched = False

    def update(self, pose: Pose, center: tuple[float, float] | None, now: float,
               *, mute_released=False):
        play_remaining = self.PLAY_SECONDS
        stop_remaining = self.STOP_SECONDS
        action = "None"
        event = ""
        if mute_released or pose is Pose.NO_HAND:
            self.mute_latched = False
        if pose is Pose.MUTE and not self.mute_latched:
            event = "Mute / Unmute"
            self.mute_latched = True

        if pose is not self.pose:
            if self.pose is Pose.PINCH and pose is not Pose.NO_HAND:
                event = "Left click"
            if pose is Pose.HELP:
                event = "Open Help"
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
            action = "Left click on release"

        if pose is Pose.NO_HAND:
            self.feedback_until = now
        if event:
            self.feedback = event
            self.feedback_until = now + self.FEEDBACK_SECONDS
        if now < self.feedback_until:
            action = self.feedback
        return PreviewState(action, play_remaining, stop_remaining)
