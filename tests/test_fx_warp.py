import math

import numpy as np
import pytest

from coverstamp.fx.compose import paste
from coverstamp.fx.warp import (
    barycentric_anchor,
    delaunay_triangles,
    paste_affine,
    pull_inside,
    similarity_from_points,
    warp_sprite,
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


def test_delaunay_triangles_index_input_points() -> None:
    points = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0], [50.0, 50.0]])

    triangles = delaunay_triangles(points)

    assert triangles.shape == (4, 3)
    assert set(np.unique(triangles)) == {0, 1, 2, 3, 4}


TRIANGLE_POINTS = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]])
TRIANGLES = np.array([[0, 1, 2], [1, 3, 2]])


def test_barycentric_anchor_inside_triangle() -> None:
    triangle, weights = barycentric_anchor(np.array([30.0, 20.0]), TRIANGLE_POINTS, TRIANGLES)

    assert triangle.tolist() == [0, 1, 2]
    assert weights.sum() == pytest.approx(1.0)
    assert np.allclose(weights @ TRIANGLE_POINTS[triangle], [30.0, 20.0])


def test_barycentric_anchor_outside_uses_nearest_triangle() -> None:
    triangle, weights = barycentric_anchor(np.array([130.0, 90.0]), TRIANGLE_POINTS, TRIANGLES)

    assert triangle.tolist() == [1, 3, 2]
    assert np.allclose(weights @ TRIANGLE_POINTS[triangle], [130.0, 90.0])


def test_warp_sprite_identity_keeps_pixels_and_pivot() -> None:
    rgba = np.zeros((10, 20, 4), np.uint8)
    rgba[..., 0] = np.arange(20, dtype=np.uint8) * 10
    rgba[..., 3] = 255

    color, alpha, pivot = warp_sprite(rgba, np.eye(2), np.array([5.0, 5.0]))

    assert np.array_equal(color, rgba[..., :3])
    assert np.allclose(alpha, 1.0)
    assert np.allclose(pivot, (5.0, 5.0))


def test_warp_sprite_scales_around_pivot() -> None:
    rgba = np.full((10, 20, 4), 255, np.uint8)

    _, alpha, pivot = warp_sprite(rgba, np.eye(2) * 2.0, np.array([10.0, 5.0]))

    assert alpha.shape == (20, 40)
    assert np.allclose(pivot, (20.0, 10.0))


def test_warp_sprite_quarter_turn_swaps_sides() -> None:
    rgba = np.full((10, 20, 4), 255, np.uint8)

    _, alpha, _ = warp_sprite(rgba, np.array([[0.0, -1.0], [1.0, 0.0]]), np.array([10.0, 5.0]))

    assert alpha.shape == (20, 10)


SQUARE = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], np.float32)


def test_pull_inside_keeps_a_point_already_inside() -> None:
    moved = pull_inside(np.float32([3, -4]), SQUARE, np.float32([0, 0]), 0.8)

    assert np.allclose(moved, (3, -4))


@pytest.mark.parametrize(
    ("point", "expected"),
    [((20, 0), (8, 0)), ((0, -30), (0, -8)), ((20, 20), (8, 8)), ((9, 0), (8, 0))],
)
def test_pull_inside_moves_a_point_toward_the_center(
    point: tuple[float, float], expected: tuple[float, float]
) -> None:
    moved = pull_inside(np.float32(point), SQUARE, np.float32([0, 0]), 0.8)

    assert np.allclose(moved, expected, atol=1e-4)


def test_pull_inside_leaves_the_center_alone() -> None:
    assert np.allclose(pull_inside(np.float32([2, 1]), SQUARE, np.float32([2, 1]), 0.8), (2, 1))
