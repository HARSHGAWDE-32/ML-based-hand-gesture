from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    inference_ms: float


class KeyticPoseModel:
    def __init__(self, directory):
        weights = directory / "model_quantized.onnx"
        config = directory / "config.json"
        preprocessor_config = directory / "preprocessor_config.json"
        if not weights.is_file() or not config.is_file():
            raise RuntimeError(f"ONNX weights or labels missing in {directory}. See README.md for setup.")
        try:
            import onnxruntime as ort

            labels = json.loads(config.read_text(encoding="utf-8-sig"))["id2label"]
            self.labels = tuple(labels[str(index)] for index in range(len(labels)))
            size = {}
            if preprocessor_config.is_file():
                size = json.loads(preprocessor_config.read_text(encoding="utf-8-sig")).get("size", {})
            width, height = size.get("width", 224), size.get("height", 224)
            if any(type(value) is not int or value < 1 for value in (width, height)):
                raise ValueError("Preprocessor width and height must be positive integers")
            self.image_size = (width, height)
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = 2
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.session = ort.InferenceSession(
                str(weights), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:
            raise RuntimeError(f"Could not load the ONNX pose model: {error}") from error
        model_input, = self.session.get_inputs()
        shape = model_input.shape
        expected = (1, 3, height, width)
        if (
            model_input.type != "tensor(float)"
            or len(shape) != len(expected)
            or any(
                dim is not None and not isinstance(dim, str) and dim != target
                for dim, target in zip(shape, expected)
            )
        ):
            raise ValueError(f"Unexpected ONNX input: {model_input.type} {shape}, expected NCHW {expected}")
        self.input_name = model_input.name

    def preprocess(self, crop):
        rgb = Image.fromarray(crop[:, :, ::-1])
        resized = rgb.resize(self.image_size, Image.Resampling.BILINEAR)
        normalized = np.asarray(resized, dtype=np.float32) * (2.0 / 255.0) - 1.0
        return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])

    def predict(self, crop):
        tensor = self.preprocess(crop)
        start = perf_counter()
        logits, *_ = self.session.run(None, {self.input_name: tensor})
        elapsed_ms = (perf_counter() - start) * 1000
        if logits.shape != (1, len(self.labels)):
            raise ValueError(f"ONNX output {logits.shape} does not match the label map")
        scores = np.exp(logits[0] - logits.max())
        index = int(scores.argmax())
        return Prediction(self.labels[index], float(scores[index] / scores.sum()), elapsed_ms)


class PoseWorker:
    """Poll without blocking, keeping at most one crop in flight."""

    MAX_AGE_SECONDS = 1.0
    FRAME_INTERVAL = 4

    def __init__(self, model):
        self.model = model
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.pending_context = None
        self.latest = None
        self.context = None
        self.error = None
        self.frame_number = 0
        self.next_submission = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.executor.shutdown(wait=False, cancel_futures=True)

    def reset_context(self):
        self.context = None
        self.pending_context = None
        self.latest = None

    def update(self, frame, landmarks, pose, now, crop_hand):
        self.frame_number += 1
        if pose != self.context:
            self.reset_context()
            self.context = pose

        if self.pending is not None and self.pending.done():
            try:
                prediction = self.pending.result()
                if self.pending_context is not None:
                    self.latest = (self.pending_context, prediction)
            except Exception as error:
                self.error = str(error)
            self.pending = None

        if (self.error is None and self.pending is None and landmarks is not None
                and self.frame_number >= self.next_submission):
            crop = crop_hand(frame, landmarks)
            if crop.size:
                self.pending = self.executor.submit(self.model.predict, crop)
                self.pending_context = now
                self.next_submission = self.frame_number + self.FRAME_INTERVAL

        if self.latest is not None and now - self.latest[0] <= self.MAX_AGE_SECONDS:
            return self.latest[1]
        return None
