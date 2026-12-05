from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

import numpy as np

from src.gestures import (
    GesturePreview, LandmarkPoseTracker, MediaEvent, MouseEvent, Pose, PreviewState,
)
from src.os_control import DesktopMapping, MouseControl
from src.preview import compose_preview, handle_help_key


class MediaControlTests(unittest.TestCase):
    def setUp(self):
        self.mouse = Mock(position=(50, 50))
        self.keyboard = Mock()
        self.keys = SimpleNamespace(media_play_pause="play", media_volume_mute="mute",
                                    media_volume_up="up", media_volume_down="down")
        self.control = MouseControl(self.mouse, "left", DesktopMapping(0, 0, 101, 101),
                                    keyboard=self.keyboard, keys=self.keys, right_button="right")
        self.gestures = GesturePreview()

    def frame(self, pose, time, center=(0.5, 0.5), **options):
        state = self.gestures.update(pose, center, time, armed=self.control.armed, **options)
        self.control.apply(self.control.frame_token(), state, pose, center, now=time)
        return state

    def test_mute_requires_full_live_hold_cooldown_and_neutral_reset(self):
        self.frame(Pose.MUTE, 0)
        self.assertIsNone(self.frame(Pose.MUTE, 0.5).media_event)
        self.control.toggle()
        self.frame(Pose.MUTE, 1)
        self.assertIsNone(self.frame(Pose.MUTE, 1.49).media_event)
        self.assertIs(self.frame(Pose.MUTE, 1.50).media_event, MediaEvent.MUTE)
        self.frame(Pose.OPEN, 1.55)
        self.frame(Pose.MUTE, 1.6)
        self.assertIsNone(self.frame(Pose.MUTE, 2.69).media_event)
        self.assertIs(self.frame(Pose.MUTE, 2.70).media_event, MediaEvent.MUTE)
        self.assertIsNone(self.frame(Pose.MUTE, 4.0).media_event)
        self.assertEqual(self.keyboard.mock_calls, [call.press("mute"), call.release("mute")] * 2)

    def test_fist_tolerates_flicker_and_disarms_without_playing_media(self):
        self.frame(Pose.FIST, 0)
        self.assertEqual(self.frame(Pose.FIST, 2.5).stop_remaining, 2.5)
        self.control.toggle()
        self.frame(Pose.FIST, 10)
        self.assertGreater(self.frame(Pose.UNKNOWN, 12.4).stop_remaining, 0)
        self.frame(Pose.UNKNOWN, 12.44)
        self.frame(Pose.UNKNOWN, 12.48)
        self.assertTrue(self.control.armed)
        self.assertIs(self.frame(Pose.FIST, 12.5, (0.53, 0.5)).mouse_event, MouseEvent.STOP)
        self.assertFalse(self.control.armed)
        self.assertEqual(self.keyboard.mock_calls, [])

    def test_fist_opening_or_expired_grace_resets_countdown(self):
        self.control.toggle()
        self.frame(Pose.FIST, 0)
        self.assertEqual(self.frame(Pose.OPEN, 2.49).stop_remaining, 2.5)
        self.assertEqual(self.frame(Pose.FIST, 2.5).stop_remaining, 2.5)
        self.frame(Pose.UNKNOWN, 4.8)
        self.assertEqual(self.frame(Pose.FIST, 5).stop_remaining, 2.5)
        for now in (7.4, 7.42, 7.44, 7.46):
            self.frame(Pose.UNKNOWN, now)
        self.assertEqual(self.frame(Pose.FIST, 7.5).stop_remaining, 2.5)
        self.assertTrue(self.control.armed)

    def test_media_controller_blocks_safe_drag_fist_and_stale_frames(self):
        self.assertFalse(self.control.trigger_play_pause())
        self.assertFalse(self.control.trigger_mute())
        self.control.toggle()
        self.frame(Pose.PINCH, 1)
        self.frame(Pose.PINCH, 1.35)
        self.mouse.press.assert_called_once_with("left")
        self.assertFalse(self.control.trigger_play_pause())
        self.assertFalse(self.control.trigger_mute())
        self.frame(Pose.FIST, 2)
        self.assertFalse(self.control.trigger_play_pause())
        self.assertFalse(self.control.trigger_mute())
        token = self.control.frame_token()
        self.frame(Pose.FIST, 12)
        self.assertFalse(self.control.armed)
        self.control.toggle()
        stale = PreviewState("", 0, 5, media_event=MediaEvent.MUTE)
        self.control.apply(token, stale, Pose.MUTE, (0.5, 0.5))
        self.assertEqual(self.keyboard.mock_calls, [])

    def test_help_pose_and_hotkey_toggle_without_keyboard_injection(self):
        for armed in (False, True):
            with self.subTest(armed=armed):
                self.setUp()
                if armed:
                    self.control.toggle()
                self.frame(Pose.HELP, 0)
                self.assertFalse(self.frame(Pose.HELP, 0.44).help_visible)
                self.assertEqual(self.frame(Pose.HELP, 0.45).action, "Help Overlay: ON")
                self.assertTrue(self.frame(Pose.HELP, 2).help_visible)
                self.assertEqual(handle_help_key(ord("H"), self.gestures, 2.1), "Help Overlay: OFF")
                self.assertFalse(self.frame(Pose.HELP, 4).help_visible)
                self.frame(Pose.UNKNOWN, 4.1)
                self.frame(Pose.HELP, 4.2)
                self.assertTrue(self.frame(Pose.HELP, 4.2 + 0.45).help_visible)
                self.assertEqual(self.keyboard.mock_calls, [])

    def test_help_cooldown_applies_after_neutral_reset(self):
        self.frame(Pose.HELP, 0)
        self.assertTrue(self.frame(Pose.HELP, 0.45).help_visible)
        self.frame(Pose.OPEN, 0.50)
        self.frame(Pose.HELP, 0.55)
        self.assertTrue(self.frame(Pose.HELP, 1.64).help_visible)
        self.assertFalse(self.frame(Pose.HELP, 0.45 + 1.20).help_visible)

    def test_fist_countdown_survives_single_missing_landmark_frame(self):
        self.control.toggle()
        self.frame(Pose.FIST, 0)
        self.assertLess(self.frame(Pose.NO_HAND, 2.45, None).stop_remaining, 0.15)
        self.assertIs(self.frame(Pose.FIST, 2.5).mouse_event, MouseEvent.STOP)

    def test_open_palm_hud_hold_and_rearming(self):
        self.frame(Pose.OPEN, 0)
        self.assertIsNone(self.frame(Pose.OPEN, 2).media_event)
        self.control.toggle()
        self.frame(Pose.OPEN, 3)
        self.assertEqual(self.frame(Pose.OPEN, 3.349).command_label, "")
        state = self.frame(Pose.OPEN, 3.35)
        self.assertEqual(state.command_label, "Play/Pause")
        self.assertFalse(state.pause_cursor)
        self.assertIsNone(self.frame(Pose.OPEN, 4.99, (0.524, 0.5)).media_event)
        self.assertIs(self.frame(Pose.OPEN, 5, (0.524, 0.5)).media_event, MediaEvent.PLAY_PAUSE)
        self.assertIsNone(self.frame(Pose.OPEN, 7).media_event)
        self.assertEqual(self.frame(Pose.OPEN, 7.1, (0.526, 0.5)).command_label, "")
        self.assertIs(self.frame(Pose.OPEN, 9.1, (0.526, 0.5)).media_event, MediaEvent.PLAY_PAUSE)
        self.frame(Pose.POINT, 10)
        self.frame(Pose.OPEN, 10.1, (0.526, 0.5))
        self.assertIs(self.frame(Pose.OPEN, 12.1, (0.526, 0.5)).media_event, MediaEvent.PLAY_PAUSE)
        self.assertEqual(self.keyboard.mock_calls, [call.press("play"), call.release("play")] * 3)

    def test_motion_cancels_help_and_invalid_right_release_cancels_click(self):
        self.control.toggle()
        self.frame(Pose.HELP, 1)
        self.frame(Pose.HELP, 1.44)
        self.assertFalse(self.frame(Pose.HELP, 1.45, (0.512, 0.5)).help_visible)
        self.frame(Pose.RIGHT_PINCH, 2.1)
        self.assertIsNone(self.frame(Pose.POINT, 2.2, right_released=False).mouse_event)
        self.mouse.click.assert_not_called()

    def test_l_shape_volume_accumulates_and_discards_horizontal_drift(self):
        self.control.toggle()
        self.frame(Pose.L_SHAPE, 0)
        self.assertFalse(self.frame(Pose.L_SHAPE, 0.099).pause_cursor)
        self.assertTrue(self.frame(Pose.L_SHAPE, 0.10, fingertip=(0.5, 0.5)).pause_cursor)
        self.assertIsNone(self.frame(Pose.L_SHAPE, 0.18, fingertip=(0.5, 0.490)).media_event)
        self.assertIs(self.frame(Pose.L_SHAPE, 0.21, fingertip=(0.5, 0.478)).media_event, MediaEvent.VOLUME_UP)
        self.assertIsNone(self.frame(Pose.L_SHAPE, 0.23, fingertip=(0.71, 0.51)).media_event)
        self.assertIsNone(self.frame(Pose.L_SHAPE, 0.30, fingertip=(0.71, 0.519)).media_event)
        self.assertIs(self.frame(Pose.L_SHAPE, 0.32, fingertip=(0.71, 0.537)).media_event, MediaEvent.VOLUME_DOWN)
        self.assertEqual(self.keyboard.mock_calls, [call.press("up"), call.release("up"),
                                                   call.press("down"), call.release("down")])

    def test_right_click_anchor_micro_adjustment_cooldown_and_recovery(self):
        self.control.mapping = DesktopMapping(0, 0, 1001, 1001, padding=0, edge_scale=1.0)
        self.control.toggle()
        for index, x in enumerate((0.45, 0.48, 0.50, 0.55)):
            self.frame(Pose.POINT, index * 0.04, (x, 0.5))
        anchor = self.mouse.position
        self.frame(Pose.RIGHT_PINCH, 0.16, (0.60, 0.5))
        self.assertEqual(self.mouse.position, anchor)
        self.frame(Pose.RIGHT_PINCH, 0.20, (0.70, 0.5))
        self.assertEqual(self.mouse.position, (anchor[0] + 15, 500))
        self.assertIs(self.frame(Pose.POINT, 0.25).mouse_event, MouseEvent.RIGHT_CLICK)
        self.assertEqual(self.mouse.position, (anchor[0] + 15, 500))
        self.frame(Pose.RIGHT_PINCH, 0.599)
        self.assertIsNone(self.frame(Pose.POINT, 0.60).mouse_event)
        self.frame(Pose.RIGHT_PINCH, 0.7)
        self.assertIsNone(self.frame(Pose.POINT, 1.10).mouse_event)
        self.mouse.click.assert_called_once_with("right", 1)
        self.frame(Pose.RIGHT_PINCH, 1.2)
        self.assertIs(self.frame(Pose.POINT, 1.3).mouse_event, MouseEvent.RIGHT_CLICK)
        self.assertEqual(self.mouse.click.call_args_list, [call("right", 1)] * 2)
        aim = self.mouse.position[0]
        self.frame(Pose.POINT, 1.34, (0.6, 0.5))
        self.assertAlmostEqual(self.mouse.position[0], 0.5 * (aim + 500) + 62.5, delta=1)
        self.frame(Pose.POINT, 1.381, (0.6, 0.5))
        self.assertEqual(self.mouse.position, (600, 500))

    def test_help_and_right_click_landmarks(self):
        points = np.zeros((21, 3))
        for base, x in zip((5, 9, 13, 17), (-0.3, 0, 0.3, 0.6)):
            points[base:base + 4, 0] = x
            points[base:base + 4, 1] = (-1, -1.25, -1.5, -1.7)
        points[4] = (-0.15, -0.95, 0)
        tracker = LandmarkPoseTracker()
        self.assertIs(tracker.update(points), Pose.HELP)
        points[12] = (0, -1.13, 0)
        points[4] = 0.51 * points[8] + 0.49 * points[12]
        self.assertIsNot(tracker.update(points), Pose.RIGHT_PINCH)
        self.assertIsNot(tracker.update(points), Pose.RIGHT_PINCH)

        extended_index = points[8].copy()
        points[8, 1] = -1.14  # The index tip is below its PIP.
        points[4] = points[12] + (0, 0, 0.41)
        self.assertIsNot(tracker.update(points), Pose.RIGHT_PINCH)
        self.assertIsNot(tracker.update(points), Pose.RIGHT_PINCH)
        points[4, 2] = 0.409
        tracker.update(None)
        self.assertIs(tracker.update(points), Pose.RIGHT_PINCH)
        points[4, 2] = 0.47
        self.assertIs(tracker.update(points), Pose.RIGHT_PINCH)
        points[4, 2] = 0.471
        self.assertIsNot(tracker.update(points), Pose.RIGHT_PINCH)
        self.assertTrue(tracker.right_released)
        points[8] = extended_index
        points[4] = points[12]
        tracker.update(points)
        self.assertIs(tracker.update(points), Pose.RIGHT_PINCH)
        points[4] = points[8]
        self.assertIs(tracker.update(points), Pose.UNKNOWN)
        self.assertFalse(tracker.right_released)
        self.assertIs(tracker.update(points), Pose.PINCH)
        for base in (9, 13, 17):
            points[base:base + 4, 1] = (-1, -1.5, -1.2, -1.1)
        points[4] = (-0.65, -0.85, 0)
        self.assertIs(tracker.update(points), Pose.L_SHAPE)

    def test_cursor_reaches_and_leaves_edges_on_consecutive_frames(self):
        self.control.toggle()
        self.frame(Pose.OPEN, 0, (0.5, 0.5))
        self.assertEqual(self.control.mapping.camera_bounds, (0.18, 0.15, 0.85, 0.78))
        self.frame(Pose.OPEN, 0.002, (0.185, 0.775))
        self.assertEqual(self.mouse.position, (0, 100))
        self.frame(Pose.OPEN, 0.004, (0.193, 0.767))
        self.assertEqual(self.mouse.position, (1, 99))

    def test_thumbs_down_landmark_hold_survives_one_flicker(self):
        points = np.zeros((21, 3))
        for base, x in zip((5, 9, 13, 17), (-0.3, 0, 0.3, 0.6)):
            points[base:base + 4, 0] = x
            points[base:base + 4, 1] = (-1, -1.5, -1.2, -1.1)
        points[4] = (-0.3, 0.4, 0)
        pose = LandmarkPoseTracker().update(points)
        self.assertIs(pose, Pose.MUTE)
        self.control.toggle()
        self.assertTrue(self.frame(pose, 0).pause_cursor)
        self.assertTrue(self.frame(Pose.UNKNOWN, 0.4).pause_cursor)
        self.assertIsNone(self.frame(pose, 0.49).media_event)
        self.assertIs(self.frame(pose, 0.50).media_event, MediaEvent.MUTE)
        self.frame(Pose.UNKNOWN, 2.0)
        self.assertIsNone(self.frame(pose, 2.1).media_event)
        self.frame(Pose.OPEN, 3)
        self.frame(pose, 3.1)
        self.frame(Pose.UNKNOWN, 3.4)
        self.assertIsNone(self.frame(pose, 3.6).media_event)
        self.assertIs(self.frame(pose, 4.1).media_event, MediaEvent.MUTE)

    def test_overlay_blends_camera_without_resizing_preview(self):
        frame = np.full((480, 640, 3), 140, dtype=np.uint8)
        state = self.frame(Pose.NO_HAND, 0, None)
        plain = compose_preview(frame, Pose.NO_HAND, state)
        handle_help_key(ord("h"), self.gestures, 1)
        state = self.frame(Pose.NO_HAND, 1.1, None)
        self.assertEqual(state.action, "Help Overlay: ON")
        overlay = compose_preview(frame, Pose.NO_HAND, state)
        self.assertEqual(plain.shape, overlay.shape)
        self.assertTrue(np.array_equal(overlay[275, 0], plain[275, 0]))
        self.assertFalse(np.array_equal(overlay[275, 100], plain[275, 100]))
        self.assertTrue(np.all(frame == 140))
