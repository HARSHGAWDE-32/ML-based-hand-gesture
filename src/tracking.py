from math import tau
from time import monotonic

import cv2
import mediapipe as mp
import numpy as np

from .gestures import palm_center


def crop_hand(frame, landmarks):
    height, width = frame.shape[:2]
    points = landmarks[:, :2] * (width, height)
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    radius = max(8.0, 0.75 * max(high - low))
    x0, y0 = np.maximum(np.floor(center - radius).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(center + radius).astype(int), (width, height))
    if x1 <= x0 or y1 <= y0:
        return frame[:0, :0]
    return frame[y0:y1, x0:x1].copy()


class HandTracker:
    def __init__(self, model_path):
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.40,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_timestamp = -1

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.landmarker.close()

    def detect(self, frame, now):
        timestamp = max(int(now * 1000), self.last_timestamp + 1)
        self.last_timestamp = timestamp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, timestamp)
        if not result.hand_landmarks:
            return None
        landmarks = np.array([(p.x, p.y, p.z) for p in result.hand_landmarks[0]])
        world = np.array([(p.x, p.y, p.z) for p in result.hand_world_landmarks[0]])
        return landmarks, world


class PalmSmoother:
    MIN_CUTOFF_HZ = 0.8
    VELOCITY_CUTOFF_HZ = 1.5
    SPEED_GAIN = 12.0

    def __init__(self):
        self.position = None
        self.previous_center = None
        self.previous_time = None
        self.velocity = np.zeros(2)

    @staticmethod
    def alpha(cutoff, dt):
        weight = tau * cutoff * dt
        return weight / (1.0 + weight)

    def update(self, landmarks, now=None):
        if landmarks is None:
            self.position = None
            self.previous_center = None
            self.previous_time = None
            self.velocity.fill(0)
            return None

        now = monotonic() if now is None else now
        center = palm_center(landmarks)
        if self.position is None:
            self.position = center.copy()
        else:
            dt = now - self.previous_time
            if dt <= 0:
                return self.position
            velocity = (center - self.previous_center) / dt
            self.velocity += self.alpha(self.VELOCITY_CUTOFF_HZ, dt) * (velocity - self.velocity)
            cutoff = self.MIN_CUTOFF_HZ + self.SPEED_GAIN * np.linalg.norm(self.velocity)
            self.position += self.alpha(cutoff, dt) * (center - self.position)
        self.previous_center = center
        self.previous_time = now
        return self.position
