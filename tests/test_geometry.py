from coverstamp.geometry import Rect


def test_rect_far_edges() -> None:
    rect = Rect(10, 20, 30, 40)

    assert rect.x1 == 40
    assert rect.y1 == 60


def test_clip_trims_to_frame() -> None:
    assert Rect(-10, -10, 50, 50).clip(100, 100) == Rect(0, 0, 40, 40)


def test_clip_outside_frame_is_none() -> None:
    assert Rect(200, 200, 10, 10).clip(100, 100) is None


def test_clip_inside_frame_is_unchanged() -> None:
    assert Rect(10, 10, 20, 20).clip(100, 100) == Rect(10, 10, 20, 20)


def test_sub_uses_normalized_corners() -> None:
    assert Rect(0, 0, 100, 200).sub((0.25, 0.25, 0.75, 0.75)) == Rect(25, 50, 50, 100)


def test_sub_is_offset_by_rect_origin() -> None:
    assert Rect(100, 50, 200, 100).sub((0.0, 0.5, 0.5, 1.0)) == Rect(100, 100, 100, 50)
