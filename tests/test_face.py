import numpy as np

from coverstamp.tracking.face import face_anchor_points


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
