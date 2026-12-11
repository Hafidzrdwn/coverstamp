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


def _indices(connections: list) -> tuple[int, ...]:
    return tuple(sorted({index for c in connections for index in (c.start, c.end)}))


_CONNECTIONS = vision.FaceLandmarksConnections
FACE_OVAL = _indices(_CONNECTIONS.FACE_LANDMARKS_FACE_OVAL)
EYES = (
    _indices(_CONNECTIONS.FACE_LANDMARKS_LEFT_EYE),
    _indices(_CONNECTIONS.FACE_LANDMARKS_RIGHT_EYE),
)
EYEBROWS = (
    _indices(_CONNECTIONS.FACE_LANDMARKS_LEFT_EYEBROW),
    _indices(_CONNECTIONS.FACE_LANDMARKS_RIGHT_EYEBROW),
)
LIPS = _indices(_CONNECTIONS.FACE_LANDMARKS_LIPS)
NOSTRILS = (48, 64, 98, 97, 2, 326, 327, 294, 278)
CHIN_CONTOUR = (150, 149, 176, 148, 152, 377, 400, 378, 379)
EYE_POINTS = (33, 133, 159, 145, 362, 263, 386, 374)
NOSE_POINTS = (168, 6, 195, 1, 2, 98, 327)
OUTER_LIP_POINTS = (61, 291, 0, 17, 40, 270, 91, 321)
WARP_LANDMARKS = FACE_OVAL + EYEBROWS[0] + EYEBROWS[1] + EYE_POINTS + NOSE_POINTS + OUTER_LIP_POINTS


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


def warp_points(points: np.ndarray) -> np.ndarray:
    return points[list(WARP_LANDMARKS)].astype(np.float32)


def expanded_oval(points: np.ndarray, expand: float) -> np.ndarray:
    oval = points[list(FACE_OVAL)]
    center = oval.mean(axis=0)
    return (center + expand * (oval - center)).astype(np.float32)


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
