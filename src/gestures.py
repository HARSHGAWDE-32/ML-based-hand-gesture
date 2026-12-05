from dataclasses import dataclass
from enum import Enum
from math import copysign, dist, tau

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
    L_SHAPE = "L-Shape"
    POINT = "One-Finger Point"
    RIGHT_PINCH = "Thumb + Middle Pinch"


class MouseEvent(Enum):
    CLICK = "Left Click"
    RIGHT_CLICK = "Right Click!"
    DRAG_START = "Drag Start"
    DROP = "Drop (Drag End)"
    STOP = "Emergency stop"


class MediaEvent(Enum):
    PLAY_PAUSE = "Media: Play/Pause"
    MUTE = "Audio: Mute Toggled"
    VOLUME_UP = "Volume Up"
    VOLUME_DOWN = "Volume Down"


COMMAND_LABELS = {Pose.OPEN: "Play/Pause", Pose.MUTE: "Mute", Pose.HELP: "Help"}


PINCH_ON = 0.41
PINCH_OFF = 0.47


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


def classify(points, previous, image_points=None):
    palm_axis = points[9] - points[0]
    palm_squared = palm_axis @ palm_axis
    if palm_squared < 1e-12:
        return Pose.NO_HAND
    scale = palm_squared ** 0.5

    # Hand-relative offsets keep finger tests stable as the hand tilts.
    offsets = (points[[8, 12, 16, 20]] - points[[6, 10, 14, 18]]) @ palm_axis / palm_squared
    curled = max(offsets) < 0
    view = points if image_points is None else image_points
    if curled:
        thumb_drop = view[4, 1] - max(view[0, 1], view[2, 1])
        view_scale = dist(view[0], view[9])
        if (view_scale > 0 and thumb_drop > 0.24 * view_scale
                and view[4, 1] - view[3, 1] > 0.12 * view_scale):
            return Pose.MUTE
        if dist(points[4], points[9]) < 0.80 * scale and not thumb_is_outward(points, scale):
            return Pose.FIST

    left = dist(points[4], points[8]) / scale
    right = dist(points[4], points[12]) / scale
    if previous is Pose.PINCH and left <= PINCH_OFF:
        return Pose.PINCH
    if previous is Pose.RIGHT_PINCH and right <= PINCH_OFF:
        return Pose.RIGHT_PINCH

    scroll = min(offsets[:2]) > 0.06 and max(offsets[2:]) < 0
    if scroll and previous is Pose.SCROLL:
        return Pose.SCROLL
    if right < PINCH_ON and right < left:
        return Pose.RIGHT_PINCH
    if left < PINCH_ON:
        return Pose.PINCH
    if scroll:
        return Pose.SCROLL

    index_up = offsets[0] > 0.10
    others_curled = max(offsets[1:]) < 0
    all_up = min(offsets) > 0.10
    if not all_up and not (index_up and others_curled and left > PINCH_OFF):
        return Pose.UNKNOWN

    def straight(base):
        mcp, pip, dip, tip = points[base:base + 4]
        return (joint_cosine(mcp, pip, dip) < -0.8
                and joint_cosine(pip, dip, tip) < -0.7
                and dist(points[0], tip) - dist(points[0], pip) > 0.12 * scale)

    if not straight(5):
        return Pose.UNKNOWN
    thumb_outward = thumb_is_outward(points, scale)
    if others_curled:
        return Pose.L_SHAPE if thumb_outward and view[8, 1] < view[6, 1] else Pose.POINT
    if all(straight(base) for base in (9, 13, 17)):
        if thumb_outward:
            return Pose.OPEN
        if min(dist(points[4], points[5]), dist(points[4], points[9])) < 0.65 * scale:
            return Pose.HELP
    return Pose.UNKNOWN


class LandmarkPoseTracker:
    def __init__(self):
        self.pose = Pose.NO_HAND
        self.right_released = False
        self.scroll_frames = 0

    def update(self, points, image_points=None):
        candidate = Pose.NO_HAND if points is None else classify(points, self.pose, image_points)
        # A held right pinch can only exit here on release, a safety pose, or lost tracking.
        self.right_released = (
            self.pose is Pose.RIGHT_PINCH
            and candidate not in (Pose.RIGHT_PINCH, Pose.PINCH, Pose.FIST, Pose.MUTE, Pose.NO_HAND)
        )
        if (self.pose in (Pose.PINCH, Pose.RIGHT_PINCH)
                and candidate in (Pose.PINCH, Pose.RIGHT_PINCH) and candidate is not self.pose):
            candidate = Pose.UNKNOWN
        self.scroll_frames = self.scroll_frames + 1 if candidate is Pose.SCROLL else 0
        self.pose = Pose.UNKNOWN if candidate is Pose.SCROLL and self.scroll_frames < 3 else candidate
        return self.pose


class CursorSmoother:
    """One Euro filter with per-axis edge snapping for the reachable desktop bounds."""

    MIN_CUTOFF_HZ = 1.8
    VELOCITY_CUTOFF_HZ = 2.0
    SPEED_GAIN = 20.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.position = self.previous = self.time = None
        self.velocity = (0.0, 0.0)

    @staticmethod
    def alpha(cutoff, dt):
        weight = tau * cutoff * dt
        return weight / (1 + weight)

    def update(self, center, now, bounds):
        left, top, right, bottom = bounds
        edges = ((left, right), (top, bottom))
        point = tuple(max(low, min(high, value)) for value, (low, high) in zip(center, edges))
        if self.previous is None:
            self.position = point
        elif now <= self.time:
            return self.position
        else:
            dt = now - self.time
            velocity_gain = self.alpha(self.VELOCITY_CUTOFF_HZ, dt)
            self.velocity = tuple(
                velocity + velocity_gain * ((target - prior) / dt - velocity)
                for velocity, target, prior in zip(self.velocity, point, self.previous)
            )
            self.position = tuple(
                target if target in limits or prior in limits else
                smoothed + self.alpha(self.MIN_CUTOFF_HZ + self.SPEED_GAIN * abs(velocity), dt)
                * (target - smoothed)
                for target, prior, limits, smoothed, velocity in
                zip(point, self.previous, edges, self.position, self.velocity)
            )
        self.previous, self.time = point, now
        return self.position


@dataclass(frozen=True)
class PreviewState:
    action: str
    command_remaining: float
    stop_remaining: float
    mode: str = "Idle"
    scroll_delta: float = 0.0
    scroll_speed: float = 0.0
    help_visible: bool = False
    mouse_event: MouseEvent | None = None
    scroll_horizontal: bool = False
    pinch_started: bool = False
    media_event: MediaEvent | None = None
    command_label: str = ""
    pause_cursor: bool = False


class GesturePreview:
    COMMAND_HOLDS = {Pose.OPEN: 2.0, Pose.HELP: 0.45, Pose.MUTE: 0.50}
    COMMAND_COOLDOWNS = {Pose.HELP: 1.20, Pose.MUTE: 1.20}
    PLAY_HUD_DELAY = 0.35
    L_SHAPE_HOLD = 0.10
    STOP_SECONDS = 2.5
    FIST_GRACE = 0.150
    FIST_GRACE_FRAMES = 3
    STEADY_SPEED = 0.40  # Frame widths per second.
    STILL_RADIUS = 0.027
    PLAY_RADIUS = 0.025
    RIGHT_CLICK_SECONDS = 0.40
    RIGHT_CLICK_COOLDOWN = 0.350
    MUTE_GRACE = 0.150
    VOLUME_STEP = 0.020
    VOLUME_INTERVAL = 0.080
    FEEDBACK_SECONDS = 0.8
    DRAG_HOLD_SECONDS = 0.35
    SCROLL_DEADZONE = 0.004
    SCROLL_EMA_ALPHA = 0.45
    AXIS_RATIO = 1.4

    def __init__(self):
        self.pose = Pose.NO_HAND
        self.left_hold = None
        self.wait_for_release = False
        self.feedback = ""
        self.feedback_until = 0.0
        self.help_visible = False
        self.command_hold = None
        self.mute_gap = None
        self.command_latched = set()
        self.command_ready_at = {}
        self.play_hold = None
        self.play_latched = False
        self.palm_sample = None
        self.fist_hold = None
        self.fist_gap = None
        self.fist_missed_frames = 0
        self.right_hold = None
        self.right_ready_at = 0.0
        self.motion_started = self.volume_point = None
        self.volume_accum = 0.0
        self.volume_ready_at = 0.0
        self.dragging = False
        self.scroll_anchor = None
        self.scroll_time = None
        self.scroll_direction = ""
        self.scroll_smoothed = None

    def toggle_help(self, now):
        self.help_visible = not self.help_visible
        self.command_ready_at[Pose.HELP] = now + self.COMMAND_COOLDOWNS[Pose.HELP]
        if self.pose is Pose.HELP:
            self.command_latched.add(Pose.HELP)
        self.feedback = "Help Overlay: ON" if self.help_visible else "Help Overlay: OFF"
        self.feedback_until = now + self.FEEDBACK_SECONDS
        return self.feedback

    def reset_input(self):
        self.command_hold = self.mute_gap = self.palm_sample = None
        self.play_hold = self.left_hold = self.right_hold = None
        self.play_latched = self.dragging = False
        self.reset_motion()
        self.update_fist(Pose.NO_HAND, None, False)

    def update_fist(self, pose, now, armed):
        if armed and pose is Pose.FIST:
            if self.fist_hold is None or (self.fist_gap is not None
                                          and now > self.fist_gap + self.FIST_GRACE):
                self.fist_hold = now
            self.fist_gap = None
            self.fist_missed_frames = 0
            return max(0.0, self.fist_hold + self.STOP_SECONDS - now)
        if armed and pose in (Pose.UNKNOWN, Pose.NO_HAND) and self.fist_hold is not None:
            if self.fist_gap is None:
                self.fist_gap = now
            self.fist_missed_frames += 1
            if (self.fist_missed_frames <= self.FIST_GRACE_FRAMES
                    and now <= self.fist_gap + self.FIST_GRACE):
                return max(0.0, self.fist_hold + self.STOP_SECONDS - now)
        self.fist_hold = self.fist_gap = None
        self.fist_missed_frames = 0
        return self.STOP_SECONDS

    def palm_steady(self, center, now):
        previous = self.palm_sample
        self.palm_sample = None if center is None else (now, tuple(center))
        if center is None:
            return False
        if previous is None:
            return True
        elapsed = now - previous[0]
        return dist(center, previous[1]) <= self.STEADY_SPEED * max(0, elapsed)

    def update_command_hold(self, pose, center, now, armed):
        if pose in (Pose.OPEN, Pose.POINT):
            self.command_latched.clear()
        elif pose is Pose.UNKNOWN:
            self.command_latched.discard(Pose.HELP)

        if (armed and self.command_hold is not None and self.command_hold[0] is Pose.MUTE
                and pose in (Pose.UNKNOWN, Pose.NO_HAND) and self.mute_gap is None):
            self.mute_gap = now
            remaining = max(0.0, self.command_hold[1] + self.COMMAND_HOLDS[Pose.MUTE] - now)
            return COMMAND_LABELS[Pose.MUTE], remaining, True, False

        steady = self.palm_steady(center, now) if pose in (Pose.MUTE, Pose.HELP) else True
        if pose not in (Pose.MUTE, Pose.HELP):
            self.palm_sample = None
        if (pose not in (Pose.MUTE, Pose.HELP) or center is None or self.dragging
                or (pose is Pose.MUTE and not armed)):
            self.command_hold = self.mute_gap = None
            return "", 0.0, False, False

        expired = self.mute_gap is not None and now > self.mute_gap + self.MUTE_GRACE
        self.mute_gap = None
        if (not steady or expired or self.command_hold is None or pose is not self.command_hold[0]
                or dist(center, self.command_hold[2]) > self.STILL_RADIUS):
            self.command_hold = (pose, now, center)
        _, started, _ = self.command_hold
        remaining = max(0.0, started + self.COMMAND_HOLDS[pose] - now)
        pause = pose is Pose.MUTE or now >= started + 0.15
        triggered = remaining == 0 and pose not in self.command_latched and now >= self.command_ready_at.get(pose, 0)
        if triggered:
            self.command_latched.add(pose)
            self.command_ready_at[pose] = now + self.COMMAND_COOLDOWNS[pose]
        return COMMAND_LABELS[pose], remaining, pause, triggered

    def update_play_hold(self, pose, center, now, armed):
        if not armed or self.dragging or pose is not Pose.OPEN or center is None:
            self.play_hold = None
            self.play_latched = False
            return "", 0.0, None
        if self.play_hold is None or dist(center, self.play_hold[1]) > self.PLAY_RADIUS:
            self.play_hold = (now, tuple(center))
            self.play_latched = False
        started = self.play_hold[0]
        if self.play_latched or now < started + self.PLAY_HUD_DELAY:
            return "", 0.0, None
        remaining = max(0.0, started + self.COMMAND_HOLDS[Pose.OPEN] - now)
        if remaining == 0:
            self.play_latched = True
            return "", 0.0, MediaEvent.PLAY_PAUSE
        return COMMAND_LABELS[Pose.OPEN], remaining, None

    def update_right_click(self, pose, now, armed, started, released):
        if pose is Pose.RIGHT_PINCH:
            if armed and not self.dragging and started:
                if now >= self.right_ready_at:
                    self.right_hold = now
            return None
        hold, self.right_hold = self.right_hold, None
        if (hold is not None and armed and released and not self.dragging
                and pose not in (Pose.NO_HAND, Pose.PINCH, Pose.FIST)
                and now < hold + self.RIGHT_CLICK_SECONDS):
            self.right_ready_at = now + self.RIGHT_CLICK_COOLDOWN
            return MouseEvent.RIGHT_CLICK
        return None

    def reset_motion(self):
        self.motion_started = self.volume_point = None
        self.volume_accum = 0.0

    def update_volume(self, center, now):
        previous, self.volume_point = self.volume_point, center
        if previous is None:
            return None
        dx, dy = (center[0] - previous[0], center[1] - previous[1])
        if abs(dy) <= abs(dx) * self.AXIS_RATIO:
            return None
        limit = 2 * self.VOLUME_STEP
        self.volume_accum = max(-limit, min(limit, self.volume_accum + dy))
        if abs(self.volume_accum) < self.VOLUME_STEP or now < self.volume_ready_at:
            return None
        self.volume_ready_at = now + self.VOLUME_INTERVAL
        direction = MediaEvent.VOLUME_UP if self.volume_accum < 0 else MediaEvent.VOLUME_DOWN
        self.volume_accum -= copysign(self.VOLUME_STEP, self.volume_accum)
        return direction

    def update(self, pose: Pose, center: tuple[float, float] | None, now: float,
               *, armed=False, scroll_center=None, fingertip=None, right_released=True):
        action = "None"
        mode = "Idle"
        scroll_delta = scroll_speed = 0.0
        scroll_horizontal = False
        if not armed:
            self.left_hold = None
            self.dragging = False
        pinch_poses = (Pose.PINCH, Pose.RIGHT_PINCH)
        if pose is Pose.NO_HAND and self.pose in pinch_poses:
            self.wait_for_release = True
        elif pose is not Pose.NO_HAND and pose not in pinch_poses:
            self.wait_for_release = False
        pinch_started = (armed and not self.wait_for_release
                         and pose in pinch_poses and pose is not self.pose)
        mouse_event = self.update_right_click(pose, now, armed, pinch_started, right_released)
        command_label, command_remaining, pause_cursor, triggered = self.update_command_hold(
            pose, center, now, armed
        )
        play_label, play_remaining, media_event = self.update_play_hold(pose, center, now, armed)
        if play_label:
            command_label, command_remaining = play_label, play_remaining
        event = mouse_event.value if mouse_event else ""
        if triggered:
            if pose is Pose.HELP:
                event = self.toggle_help(now)
            else:
                media_event = MediaEvent.MUTE
        if media_event:
            event = media_event.value

        pose_changed = pose is not self.pose
        if pose_changed:
            if self.pose is Pose.PINCH:
                if self.dragging and pose is Pose.NO_HAND:
                    event = "Drag Cancelled (Tracking Lost)"
                elif pose is not Pose.NO_HAND:
                    if self.dragging:
                        mouse_event = MouseEvent.DROP
                    elif (self.left_hold is not None and now < self.left_hold + self.DRAG_HOLD_SECONDS
                          and pose not in (Pose.FIST, Pose.MUTE)):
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
            self.left_hold = now if pinch_started and pose is Pose.PINCH else None
            self.pose = pose

        if pose is Pose.OPEN:
            action = "Move cursor"
        elif pose is Pose.PINCH:
            if (self.left_hold is not None and not self.dragging
                    and now >= self.left_hold + self.DRAG_HOLD_SECONDS):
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
                scroll_delta = amount - copysign(self.SCROLL_DEADZONE, amount)
                axis = 1 if vertical else 0
                self.scroll_anchor[axis] += scroll_delta
                self.scroll_anchor[1 - axis] = self.scroll_smoothed[1 - axis]
                scroll_speed = abs(scroll_delta) / max(now - self.scroll_time, 0.001)
                self.scroll_direction = direction
                scroll_horizontal = not vertical
                action = f"Scroll {self.scroll_direction}"
            self.scroll_time = now
            mode = f"Scrolling: {self.scroll_direction}" if scroll_delta else "Scroll ready"

        stop_remaining = self.update_fist(pose, now, armed)
        if pose is Pose.FIST and stop_remaining == 0:
            mouse_event = MouseEvent.STOP
            media_event = None
            event = mouse_event.value
        if pose is Pose.L_SHAPE and armed and center is not None and not self.dragging:
            if pose_changed or self.motion_started is None:
                self.reset_motion()
                self.motion_started = now
            pause_cursor = now >= self.motion_started + self.L_SHAPE_HOLD
            mode = "L-Shape ready" if pause_cursor else "L-Shape hold"
            if pause_cursor:
                volume = self.update_volume(center if fingertip is None else fingertip, now)
                if volume is not None and mouse_event is None:
                    media_event = volume
                    event = volume.value
        else:
            self.reset_motion()

        if pose is Pose.NO_HAND and not self.feedback.startswith("Help Overlay:"):
            self.feedback_until = now
        if event:
            self.feedback = event
            self.feedback_until = now + self.FEEDBACK_SECONDS
        if now < self.feedback_until:
            action = self.feedback
        return PreviewState(action, command_remaining, stop_remaining, mode,
                            scroll_delta, scroll_speed, self.help_visible,
                            mouse_event, scroll_horizontal, pinch_started,
                            media_event, command_label, pause_cursor)
