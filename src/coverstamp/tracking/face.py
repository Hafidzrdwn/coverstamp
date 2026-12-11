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
MIDLINE = (10, 168, 6, 195, 1, 2, 0, 17, 152)
OVAL_PAIRS = (
    (338, 109), (297, 67), (332, 103), (284, 54), (251, 21), (389, 162), (356, 127), (454, 234),
    (323, 93), (361, 132), (288, 58), (397, 172), (365, 136), (379, 150), (378, 149), (400, 176),
    (377, 148),
)  # fmt: skip
BROW_PAIRS = (
    (276, 46), (283, 53), (282, 52), (295, 65), (285, 55), (300, 70), (293, 63), (334, 105),
    (296, 66), (336, 107),
)  # fmt: skip
MIRROR_PAIRS = (
    OVAL_PAIRS
    + BROW_PAIRS
    + ((263, 33), (362, 133), (386, 159), (374, 145), (327, 98), (291, 61), (270, 40), (321, 91))
)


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


def frontal_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float64)
    midline = points[list(MIDLINE)]
    anchor = midline.mean(axis=0)
    _, _, axes = np.linalg.svd(midline - anchor)
    down = axes[0] if (points[CHIN] - points[MIDLINE[0]]) @ axes[0] > 0 else -axes[0]
    right = np.array([down[1], -down[0]])
    across, along = (points - anchor) @ right, (points - anchor) @ down
    left_side, right_side = (np.array(side) for side in zip(*MIRROR_PAIRS, strict=True))
    half_gap = (across[left_side] - across[right_side]) / 2.0
    across[left_side], across[right_side] = half_gap, -half_gap
    along[left_side] = along[right_side] = (along[left_side] + along[right_side]) / 2.0
    across[list(MIDLINE)] = 0.0
    return (anchor + np.stack([across, along], axis=1)).astype(np.float32)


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
