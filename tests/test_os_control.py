import unittest
from unittest.mock import Mock, PropertyMock, call

import numpy as np

from src.gestures import GesturePreview, LandmarkPoseTracker, Pose, PreviewState, TrackingGrace
from src.os_control import DesktopMapping, MouseControl


class MouseControlTests(unittest.TestCase):
    def setUp(self):
        self.device = Mock()
        self.left = object()
        self.mapping = DesktopMapping(-1920, -100, 3840, 1180)
        self.control = MouseControl(self.device, self.left, self.mapping)
        self.gestures = GesturePreview()

    def frame(self, pose, now, center=(0.5, 0.5), *, approaching_pinch=False, **gesture_options):
        token = self.control.frame_token()
        state = self.gestures.update(pose, center, now, **gesture_options)
        self.control.apply(token, state, pose, center, now=now, approaching_pinch=approaching_pinch)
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

    def test_dropout_grace_preserves_drag_and_expires_after_200_ms(self):
        self.start_drag()
        grace = TrackingGrace()
        self.assertEqual(grace.update(True, 1.35), (False, False))
        self.assertEqual(grace.update(False, 1.40), (True, False))
        self.assertEqual(grace.update(False, 1.40 + 0.200), (True, False))
        self.assertEqual(grace.update(True, 1.59), (False, False))
        self.frame(Pose.PINCH, 1.59)
        self.device.press.assert_called_once_with(self.left)
        self.device.release.assert_not_called()

        self.assertEqual(grace.update(False, 2), (True, False))
        self.assertEqual(grace.update(False, 2.201), (False, True))
        self.control.tracking_lost()
        self.device.release.assert_called_once_with(self.left)
        self.assertEqual(grace.update(False, 2.25), (False, False))

    def test_quick_pinch_allows_micro_adjustments_and_ramps_after_click(self):
        self.control.mapping = DesktopMapping(0, 0, 1001, 1001, padding=0)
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
        self.frame(Pose.UNKNOWN, 0.335, (0.9, 0.5), approaching_pinch=True)
        self.assertEqual(self.device.position, (720, 500))
        self.frame(Pose.UNKNOWN, 0.371, (0.9, 0.5), approaching_pinch=True)
        self.assertEqual(self.device.position, (900, 500))

    def test_high_frequency_cursor_updates_are_limited_and_deduplicated(self):
        position = PropertyMock()
        type(self.device).position = position
        self.control.toggle()
        self.frame(Pose.UNKNOWN, 0)
        for step in range(1, 9):
            self.frame(Pose.UNKNOWN, step / 1000, (0.6, 0.5))
        for step in range(10, 20):
            self.frame(Pose.UNKNOWN, step / 1000, (0.5002, 0.5))
        position.assert_called_once_with(self.mapping.position((0.5, 0.5)))
        self.frame(Pose.UNKNOWN, 0.020, (0.501, 0.5))
        self.assertEqual(position.call_count, 2)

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

    def test_drag_starts_at_anchor_then_blends_toward_hand(self):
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
        first_x = self.device.position[0]
        target_x = self.mapping.position(hand)[0]
        self.assertLess(anchor[0], first_x)
        self.assertLess(first_x, anchor[0] + (target_x - anchor[0]) // 4)
        self.frame(Pose.PINCH, 1.43, hand)
        self.assertLess(first_x, self.device.position[0])
        self.assertLess(self.device.position[0], target_x)

    def test_fist_disarms_after_ten_seconds(self):
        self.control.toggle()
        self.frame(Pose.FIST, 1)
        self.frame(Pose.FIST, 10.99)
        self.assertTrue(self.control.armed)
        self.frame(Pose.FIST, 11)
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
            pose = tracker.update(points, dragging=self.gestures.dragging)
            self.frame(pose, now, (0.5 + now / 10, 0.5),
                       pinch_releasing=tracker.pinch_releasing)
            return pose

        self.assertIs(sample(0.43, 0.9), Pose.UNKNOWN)
        self.assertIs(sample(0.42, 1.0), Pose.PINCH)
        for gap, now in ((0.45, 1.35), (0.57, 1.4), (0.45, 1.5), (0.58, 1.6)):
            self.assertIs(sample(gap, now), Pose.PINCH)
        self.device.press.assert_called_once_with(self.left)
        self.device.release.assert_not_called()
        self.assertIs(sample(0.59, 1.65), Pose.PINCH)
        self.assertIs(sample(0.59, 1.7), Pose.UNKNOWN)
        self.device.release.assert_called_once_with(self.left)

    def test_approach_damps_motion_and_click_uses_two_frame_lookback(self):
        self.control.mapping = DesktopMapping(0, 0, 1001, 1001, padding=0)
        self.control.toggle()
        tracker = LandmarkPoseTracker()
        points = np.zeros((21, 3))
        points[9, 1] = -1

        def sample(gap, now, x):
            points[4, 0] = gap
            pose = tracker.update(points, dragging=self.gestures.dragging)
            self.frame(pose, now, (x, 0.5), approaching_pinch=tracker.approaching_pinch)
            return pose

        sample(0.7, 0, 0.45)
        sample(0.7, 0.033, 0.50)
        sample(0.51, 0.066, 0.60)
        self.assertEqual(self.device.position, (530, 500))
        self.assertIs(sample(0.42, 0.099, 0.62), Pose.PINCH)
        self.assertIs(sample(0.48, 0.41, 0.62), Pose.PINCH)
        self.device.click.assert_not_called()
        self.device.click.side_effect = lambda *_: self.assertEqual(self.device.position, (500, 500))
        self.assertIs(sample(0.481, 0.44, 0.62), Pose.UNKNOWN)
        self.device.click.assert_called_once_with(self.left, 1)
        self.device.press.assert_not_called()

    def test_click_refractory_rejects_bounce_and_allows_second_click(self):
        self.control.toggle()
        self.frame(Pose.UNKNOWN, 0)
        self.frame(Pose.PINCH, 0.1)
        self.frame(Pose.UNKNOWN, 0.2)
        self.frame(Pose.PINCH, 0.259)
        self.frame(Pose.UNKNOWN, 0.27)
        self.device.click.assert_called_once_with(self.left, 1)
        self.frame(Pose.PINCH, 0.271)
        self.frame(Pose.UNKNOWN, 0.31)
        self.assertEqual(self.device.click.call_args_list, [call(self.left, 1)] * 2)

    def test_nearby_second_click_within_350_ms_uses_same_target(self):
        self.control.mapping = DesktopMapping(0, 0, 1001, 1001, padding=0)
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


if __name__ == "__main__":
    unittest.main()
