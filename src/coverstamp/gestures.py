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
    hands: Sequence[Hand], frame_w: int, frame_h: int, min_size_frac: float = 0.06
) -> Rect | None:
    if len(hands) < 2:
        return None
    best_two = sorted(hands, key=lambda hand: hand.score, reverse=True)[:2]
    (ax, ay), (bx, by) = (anchor_point(hand) for hand in best_two)
    rect = rect_from_corners(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
    rect = rect.clip(frame_w, frame_h)
    if rect is None:
        return None
    if rect.w < min_size_frac * frame_w or rect.h < min_size_frac * frame_h:
        return None
    return rect
