import unittest
from concurrent.futures import Future
from threading import Event, get_ident
from unittest.mock import Mock, patch

import numpy as np

from src.gesture_animator import DURATION, LABELS, render_frame
from src.gestures import GesturePreview, Pose
from src.live_events import LiveEventLog
from src.os_control import DesktopMapping, MouseControl
from src.preview import DEMO_QUESTIONS, HELP_HEIGHT, HELP_WIDTH, HelpAssistantPanel
from src.rag_assistant import LiveRagAssistant, RagResponse, _stdlib_tfidf


class LiveRagTests(unittest.TestCase):
    def setUp(self):
        self.events = LiveEventLog()

    def test_ring_keeps_last_fifty(self):
        for index in range(55):
            self.events.record("volume_adjusted", str(index))
        snapshot = self.events.snapshot()
        self.assertEqual([event.detail for event in snapshot], [str(i) for i in range(5, 55)])

    def test_retrieval_and_citations(self):
        with LiveRagAssistant(self.events) as assistant:
            right = assistant.answer("How do I right-click with thumb and middle?")
            volume = assistant.answer(DEMO_QUESTIONS[1])
            emergency = assistant.answer(DEMO_QUESTIONS[2])
        self.assertEqual(right.gesture_demo_id, "right_click")
        self.assertTrue(any("knowledge/gesture_guide.md" in source for source in right.citations))
        self.assertEqual(volume.gesture_demo_id, "volume_l_shape")
        self.assertIn("raise volume", volume.answer)
        self.assertIn("0.50 seconds", volume.answer)
        self.assertEqual(emergency.gesture_demo_id, "emergency_fist")
        self.assertIn("Ctrl+Alt+S", emergency.answer)

    def test_drag_drop_grounding_from_control_loop(self):
        mouse = Mock()
        button = object()
        control = MouseControl(mouse, button, DesktopMapping(0, 0, 1920, 1080),
                               event_log=self.events)
        gestures = GesturePreview()
        control.toggle()
        for pose, time in ((Pose.OPEN, 0), (Pose.PINCH, 1), (Pose.PINCH, 1.35),
                           (Pose.NO_HAND, 1.4), (Pose.NO_HAND, 1.5)):
            center = None if pose is Pose.NO_HAND else (0.5, 0.5)
            state = gestures.update(pose, center, time, armed=control.armed)
            control.apply(control.frame_token(), state, pose, center, now=time)
        mouse.release.assert_called_once_with(button)
        self.events.record("volume_adjusted", "Volume went up.")
        with LiveRagAssistant(self.events) as assistant:
            response = assistant.answer(DEMO_QUESTIONS[0])
        self.assertEqual(response.gesture_demo_id, "drag_drop")
        self.assertIn("released the left mouse button", response.answer)
        self.assertTrue(any("knowledge/troubleshooting.md" in source for source in response.citations))
        self.assertTrue(any(source.startswith("[Live Event: tracking_lost_release at ")
                            for source in response.citations))
        self.assertNotIn("Volume went up", response.answer)
        control.stop(global_hotkey=True)
        self.assertEqual([event.name for event in self.events.snapshot()],
                         ["mode_armed", "drag_started", "tracking_lost_release", "volume_adjusted",
                          "mode_disarmed", "emergency_stop_hotkey"])

    def test_fallback_retrieves_drag_guide(self):
        with patch("src.rag_assistant._tfidf_scorer", _stdlib_tfidf):
            with LiveRagAssistant(self.events) as assistant:
                response = assistant.answer(DEMO_QUESTIONS[0])
        self.assertEqual(response.gesture_demo_id, "drag_drop")
        self.assertTrue(response.citations)

    def test_query_runs_in_background(self):
        caller = get_ident()
        started = Event()
        release = Event()

        def answer(_):
            self.assertNotEqual(caller, get_ident())
            started.set()
            self.assertTrue(release.wait(3))
            return RagResponse("Done", ())

        with LiveRagAssistant(self.events) as assistant, patch.object(assistant, "answer", answer):
            future = assistant.ask_async("test")
            try:
                self.assertTrue(started.wait(2))
                self.assertFalse(future.done())
            finally:
                release.set()
            self.assertEqual(future.result(timeout=3).answer, "Done")

    def test_all_demos_render_and_end_at_three_and_a_half_seconds(self):
        self.assertEqual(DURATION, 3.5)
        for demo in LABELS:
            with self.subTest(demo=demo):
                beginning = render_frame(demo, 0)
                middle = render_frame(demo, 1.25)
                ending = render_frame(demo, DURATION)
                self.assertEqual(beginning.shape, (174, 360, 3))
                self.assertEqual(beginning.dtype, np.uint8)
                self.assertFalse(np.array_equal(beginning, middle))
                np.testing.assert_array_equal(ending, render_frame(demo, 5))

    def test_help_editor_and_animation_replay(self):
        assistant = Mock()
        future = Future()
        assistant.ask_async.return_value = future
        panel = HelpAssistantPanel(assistant)
        canvas = np.zeros((HELP_HEIGHT, HELP_WIDTH, 3), dtype=np.uint8)
        for key in (13, *map(ord, "Why x"), 8, 13):
            self.assertTrue(panel.handle_key(key, 0))
        assistant.ask_async.assert_called_once_with("Why")
        panel.draw(canvas, 1, False)
        self.assertIsNone(panel.response)
        future.set_result(RagResponse("A drag tip.", ("[Guide]",), "drag_drop"))
        panel.draw(canvas, 2, False)
        self.assertEqual(panel.animation_started, 2)
        panel.draw(canvas, 5.5, False)
        self.assertIsNotNone(panel.final_frame)
        panel.handle_key(9, 6)
        self.assertIsNone(panel.final_frame)
        self.assertEqual(panel.animation_started, 6)
