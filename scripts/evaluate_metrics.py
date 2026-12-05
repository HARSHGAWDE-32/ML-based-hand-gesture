"""Replay deterministic landmark sequences through the live control code."""

from dataclasses import dataclass, field
from math import dist, sqrt
from pathlib import Path
import platform
from statistics import fmean
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from src.gestures import CursorSmoother, GesturePreview, LandmarkPoseTracker, Pose, palm_center
from src.live_events import LiveEventLog
from src.os_control import DesktopMapping, MouseControl
from src.rag_assistant import LiveRagAssistant


ROOT = Path(__file__).resolve().parents[1]
FRAME_RATE = 60
JITTER_FRAMES = 200
CONTROL_FRAMES = 1000
RAG_QUERIES = 50
NEGATIVE_FRAMES = 500
DROP_TRIALS = 40
LOSS_TRIALS = 10


@dataclass
class InputRecorder:
    """In-memory device used at the mouse and keyboard dispatch boundary."""

    position: tuple[int, int] = (0, 0)
    actions: list = field(default_factory=list)

    def press(self, button):
        self.actions.append(("press", button))

    def release(self, button):
        self.actions.append(("release", button))

    def click(self, button, count):
        self.actions.append(("click", button, count))

    def scroll(self, x, y):
        self.actions.append(("scroll", x, y))


def hand(fingers, thumb):
    points = np.zeros((21, 3))
    points[2, :2] = (-0.45, -0.35)
    points[3, :2] = (-0.60, -0.48)
    points[4, :2] = thumb
    for base, x, extended in zip((5, 9, 13, 17), (-0.4, 0, 0.3, 0.6), fingers):
        points[base:base + 4, 0] = x
        points[base:base + 4, 1] = (
            (-1, -1.3, -1.6, -1.9) if extended else (-1, -1.35, -1.18, -1.08)
        )
    return points


OPEN = hand((True,) * 4, (-0.85, -0.75))
FIST = hand((False,) * 4, (-0.2, -0.85))
MUTE = hand((False,) * 4, (-0.6, 0.5))
PINCH = hand((True,) * 4, (-0.4, -1.9))
POINT = hand((True, False, False, False), (-0.55, -0.65))


def landmarks(shape, center):
    palm = (shape - (*palm_center(shape), 0)) * 0.1
    return palm + (*center, 0)


class Replay:
    def __init__(self, mapping):
        self.mouse = InputRecorder()
        self.keyboard = InputRecorder()
        self.events = LiveEventLog()
        keys = SimpleNamespace(media_play_pause="play", media_volume_mute="mute",
                               media_volume_up="up", media_volume_down="down")
        self.control = MouseControl(
            self.mouse, "left", mapping, live=True, keyboard=self.keyboard, keys=keys,
            right_button="right", event_log=self.events,
        )
        self.tracker = LandmarkPoseTracker()
        self.gestures = GesturePreview()

    def frame(self, index, world, image):
        # Use the preview's landmark-to-dispatch path with a 16:9 camera aspect.
        now = index / FRAME_RATE
        token = self.control.frame_token()
        aspect = 9 / 16
        image_points = image[:, :2] * (1, aspect) if image is not None else None
        pose = self.tracker.update(world, image_points)
        center = camera_center = scroll_center = fingertip = None
        if pose is not Pose.NO_HAND:
            camera_center = palm_center(image)
            center = (camera_center[0], camera_center[1] * aspect)
            if pose is Pose.SCROLL:
                scroll_center = (image_points[8] + image_points[12]) * 0.5
            elif pose is Pose.L_SHAPE:
                fingertip = image_points[8]
        state = self.gestures.update(
            pose, center, now, armed=self.control.armed, scroll_center=scroll_center,
            fingertip=fingertip, right_released=self.tracker.right_released,
        )
        self.control.apply(token, state, pose, camera_center, now=now)
        return pose, state


def measure_jitter(mapping):
    rng = np.random.default_rng(6)
    center = (0.50, 0.46)
    target = mapping.position(center)
    smoother = CursorSmoother()
    raw_errors, filtered_errors = [], []
    # Zero-mean, sub-percent normalized noise models stationary landmark shake.
    for index, sample in enumerate(rng.normal(center, 0.0015, (JITTER_FRAMES, 2))):
        smoothed = smoother.update(sample, index / FRAME_RATE, mapping.reach_bounds)
        raw_errors.append(dist(mapping.position(sample), target) ** 2)
        filtered_errors.append(dist(mapping.position(smoothed), target) ** 2)
    return sqrt(fmean(raw_errors)), sqrt(fmean(filtered_errors))


def latency_summary(samples_ns):
    values_ms = np.asarray(samples_ns) / 1_000_000
    p50, p95 = np.percentile(values_ms, (50, 95))
    return float(p50), float(p95), float(values_ms.max())


def measure_control(mapping):
    replay = Replay(mapping)
    samples = []
    # Mixed cursor motion, short clicks and sustained drags.
    for index in range(CONTROL_FRAMES + FRAME_RATE):
        phase = index % FRAME_RATE
        shape = PINCH if 10 <= phase < 15 or 25 <= phase < 55 else OPEN
        image = landmarks(shape, (0.36 + 0.004 * phase, 0.46))
        start = perf_counter_ns()
        replay.frame(index, shape, image)
        elapsed = perf_counter_ns() - start
        if index >= FRAME_RATE:
            samples.append(elapsed)
    return latency_summary(samples)


def measure_rag():
    questions = (
        "Why did my drag drop?", "How do I adjust volume and mute?",
        "How does emergency stop work?", "How do I right click?",
        "How do I open the Help overlay?",
    )
    events = LiveEventLog()
    events.record("tracking_lost_release", "The drag released after tracking was lost.")
    with LiveRagAssistant(events) as assistant:
        assistant.ask_async(questions[0]).result()  # Build the index off the clock.
        samples = []
        for index in range(RAG_QUERIES):
            start = perf_counter_ns()
            answer = assistant.ask_async(questions[index % len(questions)]).result()
            samples.append(perf_counter_ns() - start)
            if not answer.citations:
                raise RuntimeError("A benchmark question did not retrieve a guide citation.")
    return latency_summary(samples)


def measure_accidental_triggers(mapping):
    replay = Replay(mapping)
    events = frames_with_events = 0
    for index in range(NEGATIVE_FRAMES):
        segment, frame = divmod(index, 100)
        shape, expected = OPEN, Pose.OPEN
        center = (0.5, 0.46)
        if segment == 0:
            center = (0.24 + 0.005 * frame, 0.46)
        elif segment == 2:
            shape, expected = POINT.copy(), Pose.POINT
            shape[8, 1] += 0.025 * np.sin(frame)
            shape[4, 0] += 0.04 * np.cos(frame)
        elif segment == 3 and 1 <= frame < 91:
            shape, expected = FIST, Pose.FIST
        elif segment == 4 and 1 <= frame % 33 < 26:
            shape, expected = MUTE, Pose.MUTE

        pose, state = replay.frame(index, shape, landmarks(shape, center))
        if pose is not expected:
            raise RuntimeError(f"Replay frame {index} classified as {pose.value}, expected {expected.value}.")
        # Count state-machine attempts even if dispatch suppresses one, and
        # count any unsolicited device action when there was no matching event.
        attempted = int(state.mouse_event is not None) + int(state.media_event is not None)
        dispatched = bool(replay.mouse.actions or replay.keyboard.actions)
        unexpected = max(attempted, int(dispatched))
        events += unexpected
        frames_with_events += bool(unexpected)
        replay.mouse.actions.clear()
        replay.keyboard.actions.clear()
    return events, frames_with_events


def measure_drags(mapping):
    normal_completed = loss_completed = 0
    for trial in range(DROP_TRIALS + LOSS_TRIALS):
        replay = Replay(mapping)
        loses_tracking = trial >= DROP_TRIALS
        x, y = 0.35 + (trial % 10) * 0.025, 0.38 + (trial % 5) * 0.035
        direction = 1 if trial % 2 else -1
        center = (x, y)
        replay.frame(0, OPEN, landmarks(OPEN, center))
        for index in range(1, 24):
            replay.frame(index, PINCH, landmarks(PINCH, center))
        positions = [replay.mouse.position]
        for step in range(1, 6):
            center = (x + direction * 0.016 * step, y + 0.012 * step)
            replay.frame(23 + step, PINCH, landmarks(PINCH, center))
            positions.append(replay.mouse.position)

        held = replay.mouse.actions == [("press", "left")]
        moved = all(direction * (after[0] - before[0]) > 0 and after[1] > before[1]
                    for before, after in zip(positions, positions[1:]))
        end_pose = None if loses_tracking else OPEN
        end_image = None if loses_tracking else landmarks(OPEN, center)
        replay.frame(29, end_pose, end_image)
        released = replay.mouse.actions == [("press", "left"), ("release", "left")]
        replay.frame(30, end_pose, end_image)
        position_at_release = replay.mouse.position
        resumed = (center[0] + 0.06, center[1])
        replay.frame(31, OPEN, landmarks(OPEN, resumed))

        release_event = "tracking_lost_release" if loses_tracking else "drag_dropped"
        logged = [event.name for event in replay.events.snapshot()]
        if (held and moved and released and replay.mouse.position != position_at_release
                and replay.mouse.actions == [("press", "left"), ("release", "left")]
                and logged == ["drag_started", release_event] and replay.control.armed
                and not replay.gestures.dragging):
            if loses_tracking:
                loss_completed += 1
            else:
                normal_completed += 1
    return normal_completed, loss_completed


@dataclass(frozen=True)
class Evaluation:
    mapping: DesktopMapping
    raw_jitter_px: float
    smoothed_jitter_px: float
    control_ms: tuple[float, float, float]
    rag_ms: tuple[float, float, float]
    accidental_triggers: int
    false_positive_frames: int
    normal_completed: int
    loss_completed: int

    @property
    def jitter_reduction_pct(self):
        return 100 * (1 - self.smoothed_jitter_px / self.raw_jitter_px)

    @property
    def drag_success_rate(self):
        return 100 * (self.normal_completed + self.loss_completed) / (DROP_TRIALS + LOSS_TRIALS)


def evaluate(mapping):
    return Evaluation(mapping, *measure_jitter(mapping), measure_control(mapping), measure_rag(),
                      *measure_accidental_triggers(mapping), *measure_drags(mapping))


def format_report(result):
    mapping = result.mapping
    control_p50, control_p95, control_max = result.control_ms
    rag_p50, rag_p95, rag_max = result.rag_ms
    return f"""# Laptop Evaluation Report

Measured on {platform.system()} {platform.release()} with Python {platform.python_version()}
and a {mapping.width} x {mapping.height} virtual desktop.

## Cursor jitter

| Replay | Raw RMS error (px) | One Euro RMS error (px) | Reduction |
| --- | ---: | ---: | ---: |
| {JITTER_FRAMES} stationary frames at {FRAME_RATE} FPS | {result.raw_jitter_px:.3f} | {result.smoothed_jitter_px:.3f} | {result.jitter_reduction_pct:.2f}% |

RMS is the two-axis pixel distance from the known stationary target after
mapping each sample to the same desktop. Noise uses seed 6 and a standard
deviation of 0.0015 normalized units per axis.

## Response time

| Path | Samples | p50 (ms) | p95 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| Landmark classification, gesture evaluation and control dispatch | {CONTROL_FRAMES} | {control_p50:.6f} | {control_p95:.6f} | {control_max:.6f} |
| Live RAG query submission through response | {RAG_QUERIES} | {rag_p50:.6f} | {rag_p95:.6f} | {rag_max:.6f} |

Control timing starts with prepared synthetic landmarks and ends at in-memory
mouse/keyboard dispatch. Camera capture, MediaPipe inference, rendering and
Windows input injection are outside the measured interval. RAG includes
worker scheduling, retrieval, event lookup and response construction after a
warm-up query builds the index. Percentiles use linear interpolation.

## Accidental triggers and drag-and-drop

| Scenario | Successful outcomes or triggers | Rate |
| --- | ---: | ---: |
| Accidental triggers across {NEGATIVE_FRAMES} non-trigger frames | {result.accidental_triggers} triggers on {result.false_positive_frames} frames | {100 * result.false_positive_frames / NEGATIVE_FRAMES:.2f}% false-positive frames |
| Normal drag and drop | {result.normal_completed}/{DROP_TRIALS} completed | {100 * result.normal_completed / DROP_TRIALS:.2f}% |
| Mid-drag tracking loss | {result.loss_completed}/{LOSS_TRIALS} clean releases | {100 * result.loss_completed / LOSS_TRIALS:.2f}% |
| Combined drag trials | {result.normal_completed + result.loss_completed}/{DROP_TRIALS + LOSS_TRIALS} passed | {result.drag_success_rate:.2f}% |

The negative replay covers cursor sweeps, short open-palm rests, small
finger twitches, 1.50-second fist passes and 0.42-second thumbs-down passes.
Each drag trial checks movement while the button is held, exactly one release
on the first ending frame for the expected reason, and resumed cursor motion.
"""


def main(report_path=ROOT / "EVALUATION_REPORT.md", mapping=None):
    if mapping is None:
        mapping = DesktopMapping.windows() if platform.system() == "Windows" else DesktopMapping(0, 0, 1920, 1080)
    result = evaluate(mapping)
    report = format_report(result)
    report_path.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved {report_path}")
    return result


if __name__ == "__main__":
    main()
