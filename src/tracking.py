import cv2
import mediapipe as mp
import numpy as np

from .gestures import palm_center


class HandTracker:
    def __init__(self, model_path):
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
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
    def __init__(self, alpha=0.28):
        self.alpha = alpha
        self.position = None

    def update(self, landmarks):
        if landmarks is None:
            self.position = None
        else:
            center = palm_center(landmarks)
            if self.position is None:
                self.position = center
            else:
                self.position += self.alpha * (center - self.position)
        return self.position
