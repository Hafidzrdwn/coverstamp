from pathlib import Path
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

SEG_MODEL_FILES = {
    "landscape": "selfie_segmenter_landscape.tflite",
    "multiclass": "selfie_multiclass_256x256.tflite",
}


class PersonSegmenter:
    def __init__(
        self, model_path: Path, mode: Literal["video", "image"], smoothing: float = 0.4
    ) -> None:
        running_mode = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._video = mode == "video"
        self._smoothing = smoothing
        self._previous: np.ndarray | None = None

    def segment(self, frame: np.ndarray, ts_ms: int | None = None) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._video:
            if ts_ms is None:
                raise ValueError("ts_ms is required in video mode")
            result = self._segmenter.segment_for_video(image, ts_ms)
        else:
            result = self._segmenter.segment(image)
        person = _person_probability(result.confidence_masks, frame.shape[:2])
        if self._video and self._previous is not None:
            person = (1 - self._smoothing) * person + self._smoothing * self._previous
        self._previous = person
        return person

    def reset(self) -> None:
        self._previous = None

    def close(self) -> None:
        self._segmenter.close()


def _person_probability(masks: list[mp.Image], frame_shape: tuple[int, int]) -> np.ndarray:
    first = np.squeeze(masks[0].numpy_view()).astype(np.float32)
    person = first if len(masks) == 1 else 1.0 - first
    height, width = frame_shape
    if person.shape != (height, width):
        person = cv2.resize(person, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(person, 0.0, 1.0)
