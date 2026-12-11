import pytest

from coverstamp.geometry import Rect, center_rect, cover_fit, is_covered, overlay_rect, pad_box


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


def test_pad_box_grows_and_clamps() -> None:
    assert pad_box((0.0, 0.5, 0.2, 1.0)) == pytest.approx((0.0, 0.494, 0.206, 1.0))


def test_cover_fit_crops_center_of_source() -> None:
    assert cover_fit(1280, 720, 100, 100) == Rect(280, 0, 720, 720)


def test_cover_fit_tall_destination() -> None:
    assert cover_fit(1280, 720, 100, 200) == Rect(460, 0, 360, 720)


def test_overlay_rect_bottom_left_anchor() -> None:
    box = (0.0417, 0.8417, 0.2283, 0.9608)

    assert overlay_rect(box, (1200, 1200), (600, 300)) == Rect(25, 253, 56, 36)


def test_overlay_rect_top_center_anchor() -> None:
    box = (0.3370, 0.0408, 0.6644, 0.1318)

    assert overlay_rect(box, (736, 736), (736, 368)) == Rect(308, 15, 120, 33)


def test_overlay_rect_bottom_right_anchor() -> None:
    box = (0.8675, 0.9133, 0.9808, 0.9842)

    rect = overlay_rect(box, (1200, 1200), (400, 800))

    assert rect.x1 == pytest.approx(0.9808 * 400, abs=1)
    assert rect.y1 == pytest.approx(0.9842 * 800, abs=1)


def test_center_rect_takes_fraction_of_frame() -> None:
    assert center_rect(1280, 720, 0.6) == Rect(256, 144, 768, 432)


def test_rect_with_nothing_above_is_not_covered() -> None:
    assert not is_covered(Rect(100, 100, 200, 100), [])


def test_rect_inside_a_larger_one_is_covered() -> None:
    assert is_covered(Rect(100, 100, 200, 100), [Rect(50, 50, 400, 300)])


def test_rect_covered_by_two_halves_together() -> None:
    halves = [Rect(90, 90, 120, 120), Rect(200, 80, 150, 140)]

    assert is_covered(Rect(100, 100, 200, 100), halves)


def test_one_pixel_gap_keeps_rect_visible() -> None:
    halves = [Rect(90, 90, 110, 120), Rect(201, 80, 150, 140)]

    assert not is_covered(Rect(100, 100, 200, 100), halves)


def test_partial_overlap_is_not_covered() -> None:
    assert not is_covered(Rect(100, 100, 200, 100), [Rect(150, 50, 400, 300)])
