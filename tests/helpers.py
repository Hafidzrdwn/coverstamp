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


def synthetic_face_points(center: tuple[float, float], radius: float) -> np.ndarray:
    from coverstamp.tracking.face import FACE_OVAL

    rng = np.random.default_rng(11)
    points = np.float32(center) + rng.uniform(-0.5, 0.5, (478, 2)).astype(np.float32) * radius
    angles = np.linspace(0.0, 2.0 * np.pi, len(FACE_OVAL), endpoint=False)
    oval = np.stack([np.cos(angles), np.sin(angles)], axis=1) * radius
    points[list(FACE_OVAL)] = np.float32(center) + oval.astype(np.float32)
    return points
