import unittest
from unittest.mock import Mock, PropertyMock, call

import numpy as np

from src.gestures import GesturePreview, LandmarkPoseTracker, MouseEvent, Pose, PreviewState
from src.os_control import DesktopMapping, MouseControl


class MouseControlTests(unittest.TestCase):
    def setUp(self):
        self.device = Mock()
        self.left = object()
        self.mapping = DesktopMapping(-1920, -100, 3840, 1180)
        self.control = MouseControl(self.device, self.left, self.mapping)
        self.gestures = GesturePreview()

    def frame(self, pose, now, center=(0.5, 0.5), **gesture_options):
        token = self.control.frame_token()
        state = self.gestures.update(pose, center, now, armed=self.control.armed, **gesture_options)
        self.control.apply(token, state, pose, center, now=now)
        return token, state

    def start_drag(self):
        self.control.toggle()
        self.frame(Pose.OPEN, 0)
        self.frame(Pose.PINCH, 1)
        self.frame(Pose.PINCH, 1.349)
        self.device.press.assert_not_called()
        token, state = self.frame(Pose.PINCH, 1.35)
        self.device.press.assert_called_once_with(self.left)
        return token, state

    def test_tracking_loss_releases_drag_without_disarming(self):
        self.start_drag()
        self.control.tracking_lost()
        self.device.release.assert_called_once_with(self.left)
        self.assertTrue(self.control.armed)
        self.frame(Pose.NO_HAND, 1.4, None)
        self.device.release.assert_called_once_with(self.left)

    def test_global_stop_callback_releases_drag_and_disarms(self):
        self.start_drag()
        self.control.stop()  # Callback passed to GlobalHotKeys.
        self.assertFalse(self.control.armed)
        self.device.release.assert_called_once_with(self.left)

    def test_first_missing_frame_releases_drag_and_cancels_click(self):
        self.start_drag()
        self.frame(Pose.NO_HAND, 1.4, None)
        self.device.release.assert_called_once_with(self.left)
        self.assertFalse(self.gestures.dragging)
        self.assertTrue(self.control.armed)
        self.frame(Pose.PINCH, 1.5)
        self.frame(Pose.PINCH, 1.9)
        self.frame(Pose.OPEN, 2.0)
        self.device.click.assert_not_called()
        self.device.press.assert_called_once_with(self.left)
        self.frame(Pose.PINCH, 2.1)
        self.frame(Pose.OPEN, 2.2)
        self.device.click.assert_called_once_with(self.left, 1)

    def test_quick_pinch_allows_micro_adjustments_and_ramps_after_click(self):
        self.control.mapping = DesktopMapping(0, 0, 1001, 1001, padding=0, edge_scale=1.0)
        self.control.toggle()
        self.frame(Pose.UNKNOWN, 0)
        self.frame(Pose.PINCH, 0.1, (0.6, 0.5))
        self.frame(Pose.PINCH, 0.2, (0.7, 0.5))
        aim = (515, 500)
        self.assertEqual(self.device.position, aim)
        self.device.position = (100, 100)  # External movement does not change the click aim.
        self.device.click.side_effect = lambda *_: self.assertEqual(self.device.position, aim)
        self.frame(Pose.UNKNOWN, 0.3, (0.8, 0.5))
        self.device.click.assert_called_once_with(self.left, 1)
        self.device.press.assert_not_called()
        self.assertEqual(self.device.position, aim)
        self.frame(Pose.UNKNOWN, 0.335, (0.9, 0.5))
        self.assertEqual(self.device.position, (686, 500))
        self.frame(Pose.UNKNOWN, 0.386, (0.9, 0.5))
        self.assertEqual(self.device.position, (900, 500))

    def test_cursor_processes_fast_frames_and_deduplicates_stationary_pixels(self):
        position = PropertyMock()
        type(self.device).position = position
        self.control.toggle()
        self.frame(Pose.OPEN, 0)
        for step in range(1, 9):
            self.frame(Pose.OPEN, step / 1000, (0.5, 0.5))
        position.assert_called_once_with(self.mapping.position((0.5, 0.5)))
        self.frame(Pose.OPEN, 0.009, (0.185, 0.775))
        self.frame(Pose.OPEN, 0.010, (0.845, 0.155))
        self.assertEqual(position.call_args_list[-2:], [call((-1920, 1079)), call((1919, -100))])

    def test_disarm_rejects_in_flight_frame_and_pinch_release_after_rearming(self):
        stale_token, stale_state = self.start_drag()
        self.control.toggle()
        self.device.release.assert_called_once_with(self.left)
        self.control.toggle()
        self.control.apply(stale_token, stale_state, Pose.PINCH, (0, 0))
        self.frame(Pose.OPEN, 1.4)
        self.device.press.assert_called_once_with(self.left)
        self.device.release.assert_called_once_with(self.left)

        self.frame(Pose.PINCH, 2)
        self.control.stop()
        self.control.toggle()
        self.frame(Pose.OPEN, 2.1)
        self.device.press.assert_called_once_with(self.left)
        self.device.click.assert_not_called()

    def test_default_safe_and_quick_pinch_clicks_once(self):
        self.frame(Pose.OPEN, 0)
        self.frame(Pose.PINCH, 1)
        self.frame(Pose.OPEN, 1.1)
        self.assertFalse(self.control.armed)
        self.assertEqual(self.device.mock_calls, [])

        self.control.toggle()
        self.frame(Pose.OPEN, 2)
        self.frame(Pose.PINCH, 3)
        self.frame(Pose.OPEN, 3.34)
        self.frame(Pose.OPEN, 3.4)
        self.device.click.assert_called_once_with(self.left, 1)
        self.device.press.assert_not_called()
        self.device.release.assert_not_called()

    def test_drag_moves_and_drops_once(self):
        self.start_drag()
        self.frame(Pose.PINCH, 1.5, (0.85, 0.85))
        self.frame(Pose.PINCH, 1.8, (0.85, 0.85))
        self.assertEqual(self.device.position, (1919, 1079))
        self.frame(Pose.OPEN, 1.9)
        self.frame(Pose.OPEN, 2.0)
        self.device.release.assert_called_once_with(self.left)

    def test_drag_starts_at_anchor_and_tracks_only_subsequent_palm_delta(self):
        self.control.toggle()
        self.frame(Pose.OPEN, 0)
        self.frame(Pose.PINCH, 1, (0.51, 0.5))
        hand = (0.6, 0.5)
        self.frame(Pose.PINCH, 1.25, hand)
        anchor = self.device.position
        self.frame(Pose.PINCH, 1.35, hand)
        self.device.press.assert_called_once_with(self.left)
        self.assertEqual(self.device.position, anchor)
        self.frame(Pose.PINCH, 1.37, hand)
        self.assertEqual(self.device.position, anchor)
        self.frame(Pose.PINCH, 1.50, (0.61, 0.5))
        self.assertGreater(self.device.position[0], anchor[0])
        self.assertLess(self.device.position[0], self.mapping.position(hand)[0])

    def test_fist_disarms_after_two_and_a_half_seconds(self):
        self.control.toggle()
        self.frame(Pose.FIST, 1)
        self.frame(Pose.FIST, 3.49)
        self.assertTrue(self.control.armed)
        self.frame(Pose.FIST, 3.5)
        self.assertFalse(self.control.armed)

    def test_emergency_stop_event_releases_a_held_button(self):
        token, _ = self.start_drag()
        stop = PreviewState("Emergency stop", 0, 0, mouse_event=MouseEvent.STOP)
        self.control.apply(token, stop, Pose.FIST, (0.5, 0.5), now=6.35)
        self.device.release.assert_called_once_with(self.left)
        self.assertFalse(self.control.armed)

    def test_scroll_uses_both_wheel_axes(self):
        self.control.toggle()
        self.frame(Pose.UNKNOWN, 0)
        anchor = self.device.position
        self.frame(Pose.SCROLL, 0.1)
        self.frame(Pose.SCROLL, 0.2, (0.7, 0.7), scroll_center=(0.53, 0.5))
        self.device.scroll.assert_called_once_with(1, 0)
        self.frame(Pose.SCROLL, 0.3, (0.8, 0.8), scroll_center=(0.53, 0.47))
        self.device.scroll.assert_called_with(0, 1)
        self.assertEqual(self.device.position, anchor)

    def test_tilted_v_sign_requires_three_frames_and_protects_active_scroll(self):
        tracker = LandmarkPoseTracker()
        points = np.zeros((21, 3))
        points[9, 1] = -1
        points[[6, 10, 14, 18], 1] = -1.2
        points[[8, 12, 16, 20], 1] = (-1.7, -1.7, -1.1, -1.1)
        points[4, 0] = 1
        # Turn the palm axis sideways and out of the image plane.
        points = points[:, [2, 0, 1]]
        self.assertIs(tracker.update(points), Pose.UNKNOWN)
        self.assertIs(tracker.update(points), Pose.UNKNOWN)
        self.assertIs(tracker.update(points), Pose.SCROLL)
        points[4] = points[8]
        self.assertIs(tracker.update(points), Pose.SCROLL)
        points[12] = points[10]
        self.assertIs(tracker.update(points), Pose.PINCH)

    def test_closed_fist_does_not_start_pinch_with_overlapping_tips(self):
        points = np.zeros((21, 3))
        for base, x in zip((5, 9, 13, 17), (-0.2, 0, 0.2, 0.4)):
            points[base:base + 4, 0] = x
            points[base:base + 4, 1] = (-1, -1.5, -1.2, -1.1)
        points[4] = points[8]
        self.assertIs(LandmarkPoseTracker().update(points), Pose.FIST)

    def test_fractional_ticks_accumulate_on_both_axes_and_keep_remainders(self):
        self.control.toggle()
        token = self.control.frame_token()
        delta = 0.375 / self.control.SCROLL_TICKS_PER_FRAME_WIDTH
        for step, horizontal in enumerate((True, False, True, False)):
            state = PreviewState("Scroll", 2, 10, scroll_delta=delta, scroll_horizontal=horizontal)
            self.control.apply(token, state, Pose.SCROLL, (0.5, 0.5), now=step / 30)
        self.device.scroll.assert_not_called()
        for step, horizontal in enumerate((True, False, True, False, True, False, True, False), 4):
            state = PreviewState("Scroll", 2, 10, scroll_delta=delta, scroll_horizontal=horizontal)
            self.control.apply(token, state, Pose.SCROLL, (0.5, 0.5), now=step / 30)
        self.assertEqual(self.device.scroll.call_args_list, [call(1, 0), call(0, -1)] * 2)
        for args, _ in self.device.scroll.call_args_list:
            self.assertTrue(all(type(tick) is int for tick in args))

    def test_landmark_pinch_drag_stays_held_inside_hysteresis_band(self):
        tracker = LandmarkPoseTracker()
        points = np.zeros((21, 3))
        points[9, 1] = -1
        self.control.toggle()
        self.frame(Pose.UNKNOWN, 0)

        def sample(gap, now):
            points[4, 0] = gap
            pose = tracker.update(points)
            self.frame(pose, now, (0.5 + now / 10, 0.5))
            return pose

        self.assertIs(sample(0.41, 0.9), Pose.UNKNOWN)
        self.assertIs(sample(0.409, 1.0), Pose.PINCH)
        self.assertIs(sample(0.47, 1.35), Pose.PINCH)
        self.device.press.assert_called_once_with(self.left)
        self.device.release.assert_not_called()
        self.assertIs(sample(0.471, 1.36), Pose.UNKNOWN)
        self.device.release.assert_called_once_with(self.left)

    def test_left_click_uses_cursor_position_at_first_pinch_frame(self):
        self.control.mapping = DesktopMapping(0, 0, 1001, 1001, padding=0, edge_scale=1.0)
        self.control.toggle()
        self.frame(Pose.OPEN, 0, (0.45, 0.5))
        self.frame(Pose.OPEN, 0.05, (0.55, 0.5))
        anchor = self.device.position
        self.frame(Pose.PINCH, 0.10, (0.65, 0.5))
        self.assertEqual(self.device.position, anchor)
        self.frame(Pose.OPEN, 0.449, (0.65, 0.5))
        self.device.click.assert_called_once_with(self.left, 1)

    def test_nearby_second_click_within_350_ms_uses_same_target(self):
        self.control.mapping = DesktopMapping(0, 0, 1001, 1001, padding=0, edge_scale=1.0)
        self.control.toggle()
        targets = []
        self.device.click.side_effect = lambda *_: targets.append(self.device.position)
        self.frame(Pose.UNKNOWN, 0)
        self.frame(Pose.PINCH, 0.1)
        self.frame(Pose.UNKNOWN, 0.2)
        self.frame(Pose.UNKNOWN, 0.4, (0.503, 0.5))
        self.frame(Pose.PINCH, 0.45, (0.503, 0.5))
        self.frame(Pose.UNKNOWN, 0.54, (0.503, 0.5))
        self.assertEqual(targets, [(500, 500), (500, 500)])

    def test_second_click_outside_double_click_radius_keeps_its_own_target(self):
        self.control.mapping = DesktopMapping(0, 0, 1001, 1001, padding=0, edge_scale=1.0)
        self.control.toggle()
        targets = []
        self.device.click.side_effect = lambda *_: targets.append(self.device.position)
        self.frame(Pose.OPEN, 0)
        self.frame(Pose.PINCH, 0.1)
        self.frame(Pose.OPEN, 0.2)
        self.frame(Pose.OPEN, 0.35, (0.52, 0.5))
        self.frame(Pose.PINCH, 0.4, (0.52, 0.5))
        self.frame(Pose.OPEN, 0.5, (0.52, 0.5))
        self.assertEqual(targets, [(500, 500), (520, 500)])


if __name__ == "__main__":
    unittest.main()
