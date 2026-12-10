from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from coverstamp.gestures import Hand

# Lower than MediaPipe's 0.5 default so hands partly outside the frame or motion-blurred
# stay tracked; measured on samples/me.mp4.
MIN_CONFIDENCE = 0.3


class HandTracker:
    def __init__(self, model_path: Path) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=MIN_CONFIDENCE,
            min_hand_presence_confidence=MIN_CONFIDENCE,
            min_tracking_confidence=MIN_CONFIDENCE,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, ts_ms: int) -> list[Hand]:
        frame_h, frame_w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts_ms)
        hands = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness, strict=True):
            points = np.array([(lm.x * frame_w, lm.y * frame_h) for lm in landmarks], np.float32)
            hands.append(Hand(landmarks=points, score=handedness[0].score))
        return hands

    def close(self) -> None:
        self._landmarker.close()
