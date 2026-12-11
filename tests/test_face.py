import numpy as np

from coverstamp.tracking.face import FACE_OVAL, WARP_LANDMARKS, face_anchor_points, warp_points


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


def test_warp_points_add_expanded_face_oval() -> None:
    points = np.random.default_rng(2).uniform(0, 300, (478, 2)).astype(np.float32)

    plain = warp_points(points, 1.0)
    wide = warp_points(points, 1.4)

    count = len(WARP_LANDMARKS)
    assert plain.shape == (count + len(FACE_OVAL), 2)
    assert np.allclose(plain[count:], points[list(FACE_OVAL)])
    center = points[list(FACE_OVAL)].mean(axis=0)
    assert np.allclose(wide[count:] - center, 1.4 * (plain[count:] - center), atol=1e-3)
    assert np.allclose(wide[:count], points[list(WARP_LANDMARKS)])


def test_warp_landmarks_are_about_seventy_five() -> None:
    assert 70 <= len(WARP_LANDMARKS) <= 80
    assert len(set(WARP_LANDMARKS)) == len(WARP_LANDMARKS)
