from dataclasses import dataclass
from functools import cached_property
from math import dist, expm1
from threading import Lock
from time import monotonic

from .gestures import CursorSmoother, MediaEvent, MouseEvent, Pose


@dataclass(frozen=True)
class DesktopMapping:
    left: int
    top: int
    width: int
    height: int
    padding: float | None = None
    edge_scale: float = 1.02

    @cached_property
    def camera_bounds(self):
        if self.padding is not None:
            return (self.padding, self.padding, 1 - self.padding, 1 - self.padding)
        return (0.18, 0.15, 0.85, 0.78)

    @cached_property
    def reach_bounds(self):
        left, top, right, bottom = self.camera_bounds
        # Expand around the center so the cursor saturates just inside each drawn edge.
        inset_x = (right - left) * (1 - 1 / self.edge_scale) / 2
        inset_y = (bottom - top) * (1 - 1 / self.edge_scale) / 2
        return (left + inset_x, top + inset_y, right - inset_x, bottom - inset_y)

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
        left, top, right, bottom = self.reach_bounds
        x = max(0.0, min(1.0, (center[0] - left) / (right - left)))
        y = max(0.0, min(1.0, (center[1] - top) / (bottom - top)))
        return (self.left + round(x * (self.width - 1)),
                self.top + round(y * (self.height - 1)))


class MouseControl:
    GLOBAL_STOP = "<ctrl>+<alt>+s"
    SCROLL_TICKS_PER_FRAME_WIDTH = 120
    DOUBLE_CLICK_SECONDS = 0.350
    DOUBLE_CLICK_RADIUS = 4
    PINCH_GAIN = 0.15
    RECOVERY_SECONDS = 0.080
    DRAG_SMOOTH_SECONDS = 0.035
    SCROLL_INTERVAL = 1 / 60
    PINCH_POSES = (Pose.PINCH, Pose.RIGHT_PINCH)

    def __init__(self, mouse, left_button, mapping, *, live=False, keyboard=None, keys=None,
                 right_button=None, event_log=None):
        self._mouse = mouse
        self._left_button = left_button
        self._right_button = right_button
        self.mapping = mapping
        self._lock = Lock()
        self._armed = live
        self._event_log = event_log
        self._keyboard = keyboard
        self._media_keys = {} if keys is None else {
            event: getattr(keys, name, None)
            for event, name in (
                (MediaEvent.PLAY_PAUSE, "media_play_pause"),
                (MediaEvent.MUTE, "media_volume_mute"),
                (MediaEvent.VOLUME_UP, "media_volume_up"),
                (MediaEvent.VOLUME_DOWN, "media_volume_down"),
            )
        }
        self._fist_held = False
        self._generation = 0
        self._left_held = False
        self._pinch = None
        self._last_click = self._recovery = None
        self._cursor_smoother = CursorSmoother()
        self._scroll_accum_x = self._scroll_accum_y = 0.0
        self._last_position = None
        self._next_scroll = 0.0

    def _record(self, name, detail):
        if self._event_log is not None:
            self._event_log.record(name, detail)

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

    def _cancel_mouse_input(self):
        self._release_left()
        self._fist_held = False
        self._pinch = None
        self._last_click = self._recovery = None
        self._cursor_smoother.reset()
        self._scroll_accum_x = self._scroll_accum_y = 0.0
        self._last_position = None
        self._next_scroll = 0.0

    def _disarm(self):
        was_armed = self._armed
        self._armed = False
        self._generation += 1
        self._cancel_mouse_input()
        if was_armed:
            self._record("mode_disarmed", "Mouse and media controls were disarmed.")

    def stop(self, *, global_hotkey=False):
        with self._lock:
            self._disarm()
            if global_hotkey:
                self._record("emergency_stop_hotkey", "Ctrl+Alt+S stopped gesture controls.")

    def toggle(self):
        with self._lock:
            if self._armed:
                self._disarm()
            else:
                self._generation += 1
                self._armed = True
                self._record("mode_armed", "Space armed mouse and media controls.")

    def tracking_lost(self):
        with self._lock:
            self._generation += 1
            self._release_on_tracking_loss()

    def _release_on_tracking_loss(self):
        was_dragging = self._left_held
        self._cancel_mouse_input()
        if was_dragging:
            self._record("tracking_lost_release", "Tracking was lost during a drag, so the app released the left mouse button.")

    def _trigger_media(self, event):
        if (not self._armed or self._left_held or self._keyboard is None
                or self._fist_held):
            return False
        key = self._media_keys.get(event)
        if key is None:
            return False
        self._keyboard.press(key)
        self._keyboard.release(key)
        if self._event_log is not None:
            name = {
                MediaEvent.PLAY_PAUSE: "play_pause_toggled",
                MediaEvent.MUTE: "mute_toggled",
            }.get(event, "volume_adjusted")
            self._record(name, f"The app sent the Windows {event.value} key.")
        return True

    def trigger_play_pause(self):
        with self._lock:
            return self._trigger_media(MediaEvent.PLAY_PAUSE)

    def trigger_mute(self):
        with self._lock:
            return self._trigger_media(MediaEvent.MUTE)

    def apply(self, token, state, pose, center, *, now=None):
        now = monotonic() if now is None else now
        with self._lock:
            if token != self._generation or not self._armed:
                return
            event = state.mouse_event
            if event is MouseEvent.STOP:
                self._disarm()
                self._record("emergency_stop_fist", "A 2.5-second fist hold stopped gesture controls.")
                return
            if center is None or pose is Pose.NO_HAND:
                self._release_on_tracking_loss()
                return
            self._fist_held = pose is Pose.FIST
            if state.media_event is not None and event is None:
                self._trigger_media(state.media_event)

            if self._left_held and pose is not Pose.PINCH:
                self._release_left()
                self._pinch = None
                self._recovery = (now, self._last_position, self.mapping.position(center))
                self._record("drag_dropped", "The app released the left mouse button after the hand left the pinch pose.")
                return

            if pose is Pose.SCROLL:
                self._scroll(state.scroll_delta, state.scroll_horizontal, now)
            else:
                self._scroll_accum_x = self._scroll_accum_y = 0.0

            if pose in self.PINCH_POSES:
                self._cursor_smoother.reset()
                self._move_pinch(state, pose, self.mapping.position(center), now)
                return

            pinch, self._pinch = self._pinch, None
            if pinch is not None and event in (MouseEvent.CLICK, MouseEvent.RIGHT_CLICK):
                return self._click(event, pinch[3], center, now)
            if state.pause_cursor or pose in (Pose.SCROLL, Pose.FIST, Pose.MUTE):
                self._cursor_smoother.reset()
                return
            self._move(center, now)

    def _move_pinch(self, state, pose, mapped, now):
        if state.pinch_started:
            anchor = self._mouse.position
            self._pinch = (pose, anchor, mapped, anchor)
            self._recovery = None
        if self._pinch is None or self._pinch[0] is not pose:
            return
        _, anchor, start, aim = self._pinch
        if state.mouse_event is MouseEvent.DRAG_START:
            self._drag_offset = tuple(point - hand for point, hand in zip(aim, mapped))
            self._drag_position = aim
            self._drag_updated = now
            self._mouse.press(self._left_button)
            self._left_held = True
            self._record("drag_started", "A 0.35-second thumb-index hold started a left-button drag.")
        elif self._left_held:
            self._move_drag(mapped, now)
        else:
            aim = tuple(round(point + self.PINCH_GAIN * (hand - origin))
                        for point, hand, origin in zip(anchor, mapped, start))
            self._move_to(aim)
            self._pinch = (pose, anchor, start, self._last_position)

    def _click(self, event, target, center, now):
        if event is MouseEvent.CLICK:
            button = self._left_button
            if self._last_click is not None:
                previous_time, previous_target = self._last_click
                if (now <= previous_time + self.DOUBLE_CLICK_SECONDS
                        and dist(target, previous_target) <= self.DOUBLE_CLICK_RADIUS):
                    target = previous_target
            self._last_click = (now, target)
        else:
            button = self._right_button
            if button is None:
                return
        if self._mouse.position != target:
            self._mouse.position = target
        self._last_position = target
        self._mouse.click(button, 1)
        self._recovery = (now, target, self.mapping.position(center))
        return event

    def _move(self, center, now):
        smoothed = self._cursor_smoother.update(center, now, self.mapping.reach_bounds)
        target = self.mapping.position(smoothed)
        if self._recovery is not None:
            started, anchor, release_hand = self._recovery
            if now >= started + self.RECOVERY_SECONDS:
                self._recovery = None
            else:
                progress = (now - started) / self.RECOVERY_SECONDS
                blend = progress * progress * (3 - 2 * progress)
                gain = 0.25 + 0.75 * blend
                target = tuple(round(point + gain * (hand - start) + blend * (start - point))
                               for point, hand, start in zip(anchor, target, release_hand))
        self._move_to(target)

    def _move_drag(self, mapped, now):
        elapsed = now - self._drag_updated
        if elapsed <= 0:
            return
        alpha = -expm1(-elapsed / self.DRAG_SMOOTH_SECONDS)
        self._drag_position = tuple(
            current + alpha * (hand + offset - current)
            for hand, offset, current in zip(mapped, self._drag_offset, self._drag_position)
        )
        self._drag_updated = now
        self._move_to(tuple(round(value) for value in self._drag_position))

    def _move_to(self, position):
        x = min(self.mapping.left + self.mapping.width - 1, max(self.mapping.left, position[0]))
        y = min(self.mapping.top + self.mapping.height - 1, max(self.mapping.top, position[1]))
        if (x, y) != self._last_position:
            self._mouse.position = self._last_position = (x, y)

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
