import math

import numpy as np

from coverstamp.fx.compose import paste
from coverstamp.fx.warp import paste_affine, similarity_from_points


def similarity(scale: float, degrees: float, tx: float, ty: float) -> np.ndarray:
    angle = math.radians(degrees)
    cos, sin = scale * math.cos(angle), scale * math.sin(angle)
    return np.array([[cos, -sin, tx], [sin, cos, ty]])


def test_similarity_from_points_recovers_matrix() -> None:
    expected = similarity(1.5, 10.0, 30.0, -20.0)
    src = np.array([[100.0, 120.0], [180.0, 118.0], [140.0, 230.0]])
    dst = src @ expected[:, :2].T + expected[:, 2]

    assert np.allclose(similarity_from_points(src, dst), expected, atol=1e-4)


def test_similarity_from_points_uses_all_three_points() -> None:
    src = np.array([[0.0, 0.0], [100.0, 0.0], [50.0, 100.0]])
    dst = src.copy()
    dst[2, 1] += 30.0

    matrix = similarity_from_points(src, dst)

    mapped = src @ matrix[:, :2].T + matrix[:, 2]
    errors = np.linalg.norm(mapped - dst, axis=1)
    assert errors.max() < 25.0
    assert errors[:2].max() > 1.0


def test_paste_affine_with_translation_matches_paste() -> None:
    rng = np.random.default_rng(3)
    rgba = rng.integers(0, 255, (12, 20, 4), dtype=np.uint8)
    base = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    expected = base.copy()
    paste(expected, rgba[..., :3], 25, 30, rgba[..., 3].astype(np.float32) / 255.0)
    out = base.copy()

    paste_affine(out, rgba, np.array([[1.0, 0.0, 25.0], [0.0, 1.0, 30.0]]))

    assert np.abs(out.astype(int) - expected).max() <= 1


def test_paste_affine_clips_at_border() -> None:
    rgba = np.full((10, 10, 4), 255, np.uint8)
    out = np.zeros((20, 20, 3), np.uint8)

    paste_affine(out, rgba, np.array([[1.0, 0.0, 15.0], [0.0, 1.0, -5.0]]))

    assert out[0:5, 15:20].min() == 255
    assert out[6:, :].max() == 0
    assert out[:, :14].max() == 0


def test_paste_affine_outside_does_nothing() -> None:
    out = np.zeros((20, 20, 3), np.uint8)

    paste_affine(out, np.full((5, 5, 4), 255, np.uint8), np.array([[1.0, 0, 50.0], [0, 1.0, 0]]))

    assert out.max() == 0
