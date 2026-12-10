import numpy as np

from coverstamp.geometry import Rect
from coverstamp.render import box_thickness, draw_box, draw_placeholder

GREEN_BGR = (20, 255, 57)


def test_draw_box_paints_outline_only() -> None:
    img = np.zeros((720, 1280, 3), np.uint8)

    draw_box(img, Rect(100, 100, 400, 300), "#39FF14", 2)

    assert tuple(img[100, 300]) == GREEN_BGR
    assert tuple(img[250, 100]) == GREEN_BGR
    assert tuple(img[250, 300]) == (0, 0, 0)


def test_box_thickness_scales_with_frame_width() -> None:
    assert box_thickness(1280) == 2
    assert box_thickness(640) == 2
    assert box_thickness(1920) == 3


def test_draw_placeholder_fills_rect_with_grey() -> None:
    img = np.zeros((720, 1280, 3), np.uint8)

    draw_placeholder(img, Rect(100, 100, 400, 300), "c1")

    assert tuple(img[110, 110]) == (90, 90, 90)
    assert tuple(img[50, 50]) == (0, 0, 0)
    assert np.any(img[100:400, 100:500] != 90)


def test_draw_placeholder_partly_outside_frame() -> None:
    img = np.zeros((720, 1280, 3), np.uint8)

    draw_placeholder(img, Rect(1200, 650, 200, 200), "c2")

    assert tuple(img[700, 1270]) == (90, 90, 90)
