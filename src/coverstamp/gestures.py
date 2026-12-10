from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from coverstamp.geometry import Rect, rect_from_corners

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_BASE = 9


@dataclass
class Hand:
    landmarks: np.ndarray
    score: float


def anchor_point(hand: Hand) -> tuple[float, float]:
    x, y = (hand.landmarks[THUMB_TIP] + hand.landmarks[INDEX_TIP]) / 2
    return float(x), float(y)


def pinch_ratio(hand: Hand) -> float:
    tip_gap = np.linalg.norm(hand.landmarks[THUMB_TIP] - hand.landmarks[INDEX_TIP])
    palm_length = np.linalg.norm(hand.landmarks[WRIST] - hand.landmarks[MIDDLE_BASE])
    if palm_length == 0:
        return float("inf")
    return float(tip_gap / palm_length)


def box_from_hands(
    hands: Sequence[Hand],
    frame_w: int,
    frame_h: int,
    min_size_frac: float = 0.06,
    min_aspect: float = 0.5,
) -> Rect | None:
    if len(hands) < 2:
        return None
    best_two = sorted(hands, key=lambda hand: hand.score, reverse=True)[:2]
    (ax, ay), (bx, by) = (anchor_point(hand) for hand in best_two)
    corners = _stretch_to_min_aspect(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by), min_aspect)
    rect = rect_from_corners(*corners).clip(frame_w, frame_h)
    if rect is None:
        return None
    if rect.w < min_size_frac * frame_w or rect.h < min_size_frac * frame_h:
        return None
    return rect


def _stretch_to_min_aspect(
    x0: float, y0: float, x1: float, y1: float, min_aspect: float
) -> tuple[float, float, float, float]:
    width, height = x1 - x0, y1 - y0
    half_w = max(width, min_aspect * height) / 2
    half_h = max(height, min_aspect * width) / 2
    center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
    return center_x - half_w, center_y - half_h, center_x + half_w, center_y + half_h


class PinchDetector:
    def __init__(
        self, threshold: float = 0.28, release: float = 0.40, hold_s: float = 0.10
    ) -> None:
        self.threshold = threshold
        self.release = release
        self.hold_s = hold_s
        self._armed = True
        self._ready = False
        self._pinch_start: float | None = None

    def update(self, t: float, hands: Sequence[Hand]) -> bool:
        if not hands:
            return self._ready
        ratios = [pinch_ratio(hand) for hand in hands]
        if any(ratio < self.threshold for ratio in ratios):
            if self._pinch_start is None:
                self._pinch_start = t
        else:
            self._pinch_start = None
            self._ready = False

        if all(ratio > self.release for ratio in ratios):
            self._armed = True
        if self._armed and self._pinch_start is not None and t - self._pinch_start >= self.hold_s:
            self._armed = False
            self._ready = True
        return self._ready

    def consume(self) -> None:
        self._ready = False
