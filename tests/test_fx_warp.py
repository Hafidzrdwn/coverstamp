import math

import numpy as np

from coverstamp.fx.compose import paste
from coverstamp.fx.warp import (
    delaunay_triangles,
    paste_affine,
    piecewise_warp,
    similarity_from_points,
)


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


def checker_rgba(size: int = 80) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    gray = np.where((yy // 8 + xx // 8) % 2 == 0, 40, 220).astype(np.uint8)
    rgba = np.dstack([gray, 255 - gray, gray, np.full_like(gray, 255)])
    return rgba


SQUARE = np.array([[10.0, 10.0], [70.0, 10.0], [70.0, 70.0], [10.0, 70.0]])
SQUARE_TRIANGLES = np.array([[0, 1, 2], [0, 2, 3]])


def test_piecewise_warp_identity_keeps_triangle_insides() -> None:
    rgba = checker_rgba()

    out = piecewise_warp(rgba, SQUARE, SQUARE, SQUARE_TRIANGLES, (80, 80))

    inside = (slice(12, 68), slice(12, 68))
    assert np.abs(out[inside].astype(int) - rgba[inside]).max() <= 1
    assert out[:8, :, 3].max() == 0
    assert out[:, 72:, 3].max() == 0


def test_piecewise_warp_translation_shifts_pattern() -> None:
    rgba = checker_rgba()

    out = piecewise_warp(rgba, SQUARE, SQUARE + (10.0, 5.0), SQUARE_TRIANGLES, (100, 100))

    moved = out[5 + 14 : 5 + 66, 10 + 14 : 10 + 66].astype(int)
    assert np.abs(moved - rgba[14:66, 14:66]).max() <= 1


def test_piecewise_warp_clips_at_output_border() -> None:
    out = piecewise_warp(checker_rgba(), SQUARE, SQUARE - 30.0, SQUARE_TRIANGLES, (60, 60))

    assert out.shape == (60, 60, 4)
    assert out[:35, :35, 3].min() == 255


def test_delaunay_triangles_index_input_points() -> None:
    points = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0], [50.0, 50.0]])

    triangles = delaunay_triangles(points)

    assert triangles.shape == (4, 3)
    assert set(np.unique(triangles)) == {0, 1, 2, 3, 4}
