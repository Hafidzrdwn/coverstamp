from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

FACE_MODEL = "face_landmarker.task"
IMAGE_LEFT_EYE = (33, 133)
IMAGE_RIGHT_EYE = (362, 263)
CHIN = 152


@dataclass
class FaceLandmarks:
    points: np.ndarray


def face_anchor_points(points: np.ndarray) -> np.ndarray:
    return np.array(
        [
            points[list(IMAGE_LEFT_EYE)].mean(axis=0),
            points[list(IMAGE_RIGHT_EYE)].mean(axis=0),
            points[CHIN],
        ],
        np.float32,
    )


class FaceTracker:
    def __init__(self, model_path: Path, mode: Literal["video", "image"]) -> None:
        running_mode = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._video = mode == "video"

    def detect(self, frame: np.ndarray, ts_ms: int | None = None) -> FaceLandmarks | None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._video:
            if ts_ms is None:
                raise ValueError("ts_ms is required in video mode")
            result = self._landmarker.detect_for_video(image, ts_ms)
        else:
            result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        height, width = frame.shape[:2]
        points = [(lm.x * width, lm.y * height) for lm in result.face_landmarks[0]]
        return FaceLandmarks(np.array(points, np.float32))

    def close(self) -> None:
        self._landmarker.close()
