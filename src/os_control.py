from dataclasses import dataclass
from math import dist, expm1
from threading import Lock
from time import monotonic

from .gestures import ClickLookback, MouseEvent, Pose


@dataclass(frozen=True)
class DesktopMapping:
    left: int
    top: int
    width: int
    height: int
    padding: float = 0.15

    @classmethod
    def windows(cls):
        from ctypes import c_void_p, windll

        user32 = windll.user32
        # Keep the virtual desktop bounds and cursor coordinates in physical pixels.
        try:
            per_monitor_aware = user32.SetProcessDpiAwarenessContext(c_void_p(-4))
        except AttributeError:
            per_monitor_aware = False
        if not per_monitor_aware:
            user32.SetProcessDPIAware()
        return cls(*(user32.GetSystemMetrics(index) for index in (76, 77, 78, 79)))

    def position(self, center):
        x, y = (
            max(0.0, min(1.0, (value - self.padding) / (1 - 2 * self.padding)))
            for value in center
        )
        return (self.left + round(x * (self.width - 1)),
                self.top + round(y * (self.height - 1)))


class MouseControl:
    GLOBAL_STOP = "<ctrl>+<alt>+s"
    SCROLL_TICKS_PER_FRAME_WIDTH = 120
    CLICK_REFRACTORY = 0.060
    DOUBLE_CLICK_SECONDS = 0.350
    DOUBLE_CLICK_RADIUS = 4
    DRAG_BLEND_SECONDS = 0.100
    DRAG_SMOOTH_SECONDS = 0.035
    MOVE_INTERVAL = 1 / 120
    SCROLL_INTERVAL = 1 / 60
    CURSOR_BLOCKING_POSES = (Pose.NO_HAND, Pose.FIST, Pose.PINCH, Pose.SCROLL)

    def __init__(self, mouse, left_button, mapping, *, live=False):
        self._mouse = mouse
        self._left_button = left_button
        self.mapping = mapping
        self._lock = Lock()
        self._armed = live
        self._generation = 0
        self._left_held = False
        self._pinch_ready = False
        self._drag_offset = None
        self._last_click = None
        self._click_recovery = None
        self._click_ready_at = 0.0
        self._click_anchor = None
        self._pinch_hand = None
        self._click_aim = None
        self._lookback = ClickLookback()
        self._scroll_accum_x = self._scroll_accum_y = 0.0
        self._last_position = None
        self._next_move = self._next_scroll = 0.0

    @property
    def armed(self):
        with self._lock:
            return self._armed

    def frame_token(self):
        with self._lock:
            return self._generation

    def _release_left(self):
        if self._left_held:
            self._mouse.release(self._left_button)
            self._left_held = False
            self._drag_offset = None

    def _cancel_mouse_input(self):
        self._release_left()
        self._pinch_ready = False
        self._last_click = None
        self._click_recovery = None
        self._click_ready_at = 0.0
        self._click_anchor = None
        self._pinch_hand = None
        self._click_aim = None
        self._lookback.clear()
        self._scroll_accum_x = self._scroll_accum_y = 0.0
        self._last_position = None
        self._next_move = self._next_scroll = 0.0

    def _disarm(self):
        self._armed = False
        self._generation += 1
        self._cancel_mouse_input()

    def stop(self):
        with self._lock:
            self._disarm()

    def toggle(self):
        with self._lock:
            if self._armed:
                self._disarm()
            else:
                self._generation += 1
                self._armed = True

    def tracking_lost(self):
        with self._lock:
            self._generation += 1
            self._cancel_mouse_input()

    def apply(self, token, state, landmark_pose, center, *, approaching_pinch=False, now=None):
        now = monotonic() if now is None else now
        with self._lock:
            if token != self._generation or not self._armed:
                return
            if state.mouse_event is MouseEvent.STOP:
                self._disarm()
                return
            if center is None or landmark_pose is Pose.NO_HAND:
                self._cancel_mouse_input()
                return

            if state.pinch_started:
                self._click_anchor = (
                    self._lookback.anchor(now, self._mouse.position)
                    if now >= self._click_ready_at else None
                )
                self._pinch_hand = self.mapping.position(center)
                self._click_aim = self._click_anchor
                self._click_recovery = None
                self._pinch_ready = True
            clicked = False
            if state.mouse_event is MouseEvent.DROP:
                self._release_left()
            if landmark_pose is not Pose.PINCH:
                if state.mouse_event is MouseEvent.CLICK and self._click_anchor is not None:
                    target = self._click_aim
                    if self._last_click is not None:
                        previous_time, previous_target = self._last_click
                        if (now <= previous_time + self.DOUBLE_CLICK_SECONDS
                                and dist(target, previous_target) <= self.DOUBLE_CLICK_RADIUS):
                            target = previous_target
                    self._restore_anchor(target)
                    self._mouse.click(self._left_button, 1)
                    self._last_click = (now, target)
                    self._click_recovery = (now, target, self.mapping.position(center))
                    self._click_ready_at = now + self.CLICK_REFRACTORY
                    clicked = True
                self._pinch_ready = False
                self._click_anchor = None
                self._pinch_hand = self._click_aim = None
            if (state.mouse_event is MouseEvent.DRAG_START and self._pinch_ready
                    and not self._left_held):
                # Begin the drag where the pointer is after any pinch micro-adjustments.
                anchor_x, anchor_y = self._mouse.position
                self._last_position = (anchor_x, anchor_y)
                hand_x, hand_y = self.mapping.position(center)
                self._drag_offset = (anchor_x - hand_x, anchor_y - hand_y)
                self._drag_position = (anchor_x, anchor_y)
                self._drag_started = self._drag_updated = now
                self._left_held = True
                self._mouse.press(self._left_button)

            released_pinch = state.mouse_event in (MouseEvent.CLICK, MouseEvent.DROP)
            if self._left_held:
                self._move_drag(center, now)
            elif landmark_pose is Pose.PINCH and self._click_anchor is not None:
                if now >= self._next_move:
                    target = self._lookback.pinch_target(
                        self._click_anchor, self._pinch_hand, self.mapping.position(center)
                    )
                    self._move_to(target, now)
                    self._click_aim = self._last_position
                self._lookback.clear()
            elif not released_pinch and landmark_pose not in self.CURSOR_BLOCKING_POSES:
                self._move(center, now, approaching_pinch)
            else:
                self._lookback.clear()
            if landmark_pose is Pose.SCROLL and not self._left_held:
                self._scroll(state.scroll_delta, state.scroll_horizontal, now)
            else:
                self._scroll_accum_x = self._scroll_accum_y = 0.0
            return clicked

    def _restore_anchor(self, anchor):
        if self._mouse.position != anchor:
            self._mouse.position = anchor
        self._last_position = anchor

    def _move(self, center, now, approaching_pinch):
        mapped = self.mapping.position(center)
        target = self._lookback.target(
            mapped, self._last_position, approaching_pinch and self._click_recovery is None
        )
        if self._click_recovery is not None:
            started, click, release_hand = self._click_recovery
            if now >= started + self._lookback.RECOVERY_SECONDS:
                self._click_recovery = None
            else:
                target = self._lookback.recovery_target(click, release_hand, mapped, now - started)
        if now >= self._next_move:
            self._move_to(target, now)
        if self._last_position is not None:
            self._lookback.positions.append((now, self._last_position))

    def _move_drag(self, center, now):
        elapsed = now - self._drag_updated
        if elapsed <= 0:
            return
        progress = min(1.0, (now - self._drag_started) / self.DRAG_BLEND_SECONDS)
        remaining = 1.0 - progress * progress * (3.0 - 2.0 * progress)
        alpha = -expm1(-elapsed / self.DRAG_SMOOTH_SECONDS)
        self._drag_position = tuple(
            current + alpha * (hand + offset * remaining - current)
            for hand, offset, current in zip(
                self.mapping.position(center), self._drag_offset, self._drag_position
            )
        )
        self._drag_updated = now
        if now >= self._next_move:
            self._move_to(tuple(round(value) for value in self._drag_position), now)

    def _move_to(self, position, now):
        x, y = position
        if self._last_position is not None:
            previous_x, previous_y = self._last_position
            if (x - previous_x) ** 2 + (y - previous_y) ** 2 < 4:
                return
        self._mouse.position = self._last_position = (x, y)
        self._next_move = now + self.MOVE_INTERVAL

    def _scroll(self, delta, horizontal, now):
        # Camera Y increases downward, while positive wheel Y scrolls up.
        ticks = delta * self.SCROLL_TICKS_PER_FRAME_WIDTH
        if horizontal:
            self._scroll_accum_x += ticks
        else:
            self._scroll_accum_y -= ticks
        if now < self._next_scroll:
            return
        dx, dy = int(self._scroll_accum_x), int(self._scroll_accum_y)
        if dx or dy:
            self._scroll_accum_x -= dx
            self._scroll_accum_y -= dy
            self._mouse.scroll(dx, dy)
            self._next_scroll = now + self.SCROLL_INTERVAL
