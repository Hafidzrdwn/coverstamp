import numpy as np

from coverstamp.gestures import Hand


def make_hand(
    center: tuple[float, float], size: float, pinch_ratio: float = 0.6, score: float = 0.9
) -> Hand:
    cx, cy = center
    landmarks = np.zeros((21, 2), np.float32)
    landmarks[:] = (cx, cy)
    landmarks[0] = (cx, cy + size / 2)
    landmarks[9] = (cx, cy - size / 2)
    half_gap = pinch_ratio * size / 2
    landmarks[4] = (cx - half_gap, cy)
    landmarks[8] = (cx + half_gap, cy)
    return Hand(landmarks=landmarks, score=score)
