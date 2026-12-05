from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.evaluate_metrics import main
from src.os_control import DesktopMapping


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            path = Path(directory) / "EVALUATION_REPORT.md"
            cls.result = main(path, DesktopMapping(0, 0, 1920, 1080))
            cls.report = path.read_text(encoding="utf-8")
            cls.output = output.getvalue()

    def test_jitter_and_latency_metrics(self):
        self.assertGreater(self.result.jitter_reduction_pct, 50)
        for p50, p95, maximum in (self.result.control_ms, self.result.rag_ms):
            self.assertGreater(p50, 0)
            self.assertLessEqual(p50, p95)
            self.assertLessEqual(p95, maximum)

    def test_negative_replay_and_drag_trials(self):
        self.assertEqual(self.result.accidental_triggers, 0)
        self.assertEqual(self.result.false_positive_frames, 0)
        self.assertEqual(self.result.drag_success_rate, 100.0)
        self.assertEqual(self.result.normal_completed, 40)
        self.assertEqual(self.result.loss_completed, 10)

    def test_markdown_report_is_written_and_printed(self):
        self.assertTrue(self.output.startswith(self.report))
        self.assertIn("| Raw RMS error (px) |", self.report)
        self.assertIn("| 1000 |", self.report)
        self.assertIn("| 50 |", self.report)
        self.assertIn("| 0 triggers on 0 frames |", self.report)
        self.assertIn("| 50/50 passed | 100.00% |", self.report)


if __name__ == "__main__":
    unittest.main()
