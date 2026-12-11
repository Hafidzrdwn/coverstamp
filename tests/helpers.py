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


def frontal_face_points(center: tuple[float, float], half_width: float) -> np.ndarray:
    from mediapipe.tasks.python import vision

    from coverstamp.tracking.face import BROW_PAIRS

    cx, cy = center
    half_height = 1.25 * half_width
    points = synthetic_face_points(center, half_width)
    loop = [c.start for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL]
    angles = np.radians(-90.0 + 360.0 * np.arange(len(loop)) / len(loop))
    points[loop, 0] = cx + half_width * np.cos(angles)
    points[loop, 1] = cy + half_height * np.sin(angles)
    right_side = {
        263: (0.55, -0.15),
        362: (0.2, -0.15),
        386: (0.37, -0.22),
        374: (0.37, -0.08),
        327: (0.12, 0.15),
        291: (0.3, 0.45),
        270: (0.15, 0.38),
        321: (0.15, 0.52),
    }
    for step, (index, _) in enumerate(BROW_PAIRS):
        right_side[index] = (0.15 + 0.05 * step, -0.33 - 0.01 * (step % 2))
    mirror = {a: b for a, b in BROW_PAIRS} | {
        263: 33,
        362: 133,
        386: 159,
        374: 145,
        327: 98,
        291: 61,
        270: 40,
        321: 91,
    }
    for index, (dx, dy) in right_side.items():
        points[index] = (cx + dx * half_width, cy + dy * half_height)
        points[mirror[index]] = (cx - dx * half_width, cy + dy * half_height)
    for index, dy in {168: -0.2, 6: -0.1, 195: 0.0, 1: 0.1, 2: 0.17, 0: 0.37, 17: 0.55}.items():
        points[index] = (cx, cy + dy * half_height)
    return points
