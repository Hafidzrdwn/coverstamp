import numpy as np
import pytest
from helpers import frontal_face_points

from coverstamp.tracking.face import (
    FACE_OVAL,
    MIDLINE,
    MIRROR_PAIRS,
    WARP_LANDMARKS,
    expanded_oval,
    face_anchor_points,
    frontal_points,
    warp_points,
)


def test_face_anchor_points_uses_eye_corners_and_chin() -> None:
    points = np.zeros((478, 2), np.float32)
    points[33] = (100, 200)
    points[133] = (140, 210)
    points[362] = (200, 210)
    points[263] = (240, 200)
    points[152] = (170, 330)

    anchors = face_anchor_points(points)

    assert anchors.shape == (3, 2)
    assert np.allclose(anchors, [[120, 205], [220, 205], [170, 330]])


def test_warp_points_are_the_face_mesh_subset() -> None:
    points = np.random.default_rng(2).uniform(0, 300, (478, 2)).astype(np.float32)

    assert np.array_equal(warp_points(points), points[list(WARP_LANDMARKS)])


def test_expanded_oval_grows_from_the_oval_center() -> None:
    points = np.random.default_rng(2).uniform(0, 300, (478, 2)).astype(np.float32)
    oval = points[list(FACE_OVAL)]
    center = oval.mean(axis=0)

    assert np.allclose(expanded_oval(points, 1.4) - center, 1.4 * (oval - center), atol=1e-3)


def test_warp_landmarks_are_about_seventy_five() -> None:
    assert 70 <= len(WARP_LANDMARKS) <= 80
    assert len(set(WARP_LANDMARKS)) == len(WARP_LANDMARKS)


def test_every_warp_landmark_has_a_mirror_or_sits_on_the_midline() -> None:
    paired = [index for pair in MIRROR_PAIRS for index in pair]

    assert len(paired) == len(set(paired))
    assert not set(paired) & set(MIDLINE)
    assert set(paired) | set(MIDLINE) == set(WARP_LANDMARKS)


def warp_shape(points: np.ndarray) -> np.ndarray:
    warp = warp_points(points)
    return warp - warp.mean(axis=0)


def test_frontal_points_keep_a_frontal_face() -> None:
    face = frontal_face_points((300.0, 300.0), 100.0)

    assert np.allclose(warp_shape(frontal_points(face)), warp_shape(face), atol=0.05)


def test_frontal_points_straighten_a_tilted_face() -> None:
    face = frontal_face_points((300.0, 300.0), 100.0)
    turn = np.radians(20.0)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    tilted = (face - 300.0) @ rotation.T + 300.0

    assert np.allclose(warp_shape(frontal_points(tilted)), warp_shape(face), atol=0.05)


def test_frontal_points_even_out_a_turned_face() -> None:
    face = frontal_face_points((300.0, 300.0), 100.0)
    turned = face.copy()
    near_side = turned[:, 0] > 300.0
    turned[near_side, 0] = 300.0 + 0.6 * (turned[near_side, 0] - 300.0)

    frontal = frontal_points(turned)

    for a, b in MIRROR_PAIRS:
        expected = 0.8 * abs(face[a, 0] - face[b, 0])
        assert abs(frontal[a, 0] - frontal[b, 0]) == pytest.approx(expected, abs=0.05)
        assert frontal[a, 1] == pytest.approx(frontal[b, 1], abs=0.05)
        assert frontal[a, 0] + frontal[b, 0] == pytest.approx(2 * frontal[MIDLINE[0], 0], abs=0.05)
