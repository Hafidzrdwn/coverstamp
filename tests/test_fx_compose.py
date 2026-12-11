import time

import cv2
import numpy as np
import pytest

from coverstamp.fx.compose import (
    add_drop_shadow,
    alpha_over,
    feather,
    inner_feather,
    paste,
    soften_alpha,
    split_alpha_parts,
)


def images() -> tuple[np.ndarray, np.ndarray]:
    return np.full((20, 30, 3), 40, np.uint8), np.full((20, 30, 3), 200, np.uint8)


def test_alpha_zero_keeps_dst() -> None:
    dst, src = images()

    assert np.array_equal(alpha_over(dst, src, np.zeros((20, 30), np.float32)), dst)


def test_alpha_one_gives_src() -> None:
    dst, src = images()

    assert np.array_equal(alpha_over(dst, src, np.ones((20, 30), np.float32)), src)


def test_alpha_half_averages() -> None:
    dst, src = images()

    out = alpha_over(dst, src, np.full((20, 30), 0.5, np.float32))

    assert np.all(np.abs(out.astype(int) - 120) <= 1)


def test_paste_top_left_outside_writes_only_overlap() -> None:
    dst = np.zeros((50, 60, 3), np.uint8)

    paste(dst, np.full((20, 20, 3), 255, np.uint8), -10, -10)

    assert dst[:10, :10].min() == 255
    assert dst[10:].max() == 0
    assert dst[:, 10:].max() == 0


def test_paste_beyond_bottom_right_is_safe() -> None:
    dst = np.zeros((50, 60, 3), np.uint8)

    paste(dst, np.full((20, 20, 3), 255, np.uint8), 55, 45)
    paste(dst, np.full((20, 20, 3), 255, np.uint8), 100, 100)

    assert dst[45:, 55:].min() == 255
    assert int(dst.sum()) == 5 * 5 * 3 * 255


def test_paste_with_alpha_blends() -> None:
    dst = np.zeros((10, 10, 3), np.uint8)

    paste(dst, np.full((4, 4, 3), 200, np.uint8), 2, 2, np.full((4, 4), 0.5, np.float32))

    assert abs(int(dst[3, 3, 0]) - 100) <= 1
    assert int(dst[0, 0, 0]) == 0


def test_feather_softens_edge_and_stays_in_range() -> None:
    mask = np.zeros((40, 40), np.float32)
    mask[:, 20:] = 1

    soft = feather(mask, 3.0)

    assert 0.2 < soft[20, 20] < 0.8
    assert soft.min() >= 0 and soft.max() <= 1


def test_feather_zero_sigma_is_identity() -> None:
    mask = np.random.default_rng(0).random((10, 10)).astype(np.float32)

    assert np.array_equal(feather(mask, 0.0), mask)


def test_wide_feather_matches_full_resolution_blur() -> None:
    mask = np.zeros((420, 500), np.float32)
    mask[80:400, 150:380] = 1.0
    exact = np.clip(cv2.GaussianBlur(mask, (0, 0), 12.5), 0, 1)

    assert np.abs(feather(mask, 12.5) - exact).max() < 0.03


def test_wide_feather_is_fast() -> None:
    mask = np.zeros((720, 1280), np.float32)
    mask[100:600, 300:900] = 1.0
    feather(mask, 20.0)

    start = time.perf_counter()
    for _ in range(10):
        feather(mask, 20.0)

    assert (time.perf_counter() - start) / 10 < 0.010


def test_inner_feather_stays_inside_mask() -> None:
    mask = np.zeros((40, 60), np.float32)
    mask[:, 30:] = 1

    soft = inner_feather(mask, 3.0)

    assert soft[:, :30].max() == 0.0
    assert 0.0 < soft[20, 32] < 1.0
    assert soft[20, 50] == pytest.approx(1.0, abs=1e-3)


def test_split_alpha_parts_isolates_each_piece() -> None:
    rgba = np.zeros((60, 60, 4), np.uint8)
    rgba[..., :3] = 90
    rgba[10:50, 10:15, 3] = 255
    rgba[45:50, 10:50, 3] = 255
    rgba[20:30, 30:40, 3] = 255
    rgba[2:4, 55:57, 3] = 255

    parts = split_alpha_parts(rgba, min_area=10)

    assert sorted((x, y, crop.shape[:2]) for crop, x, y in parts) == [
        (10, 10, (40, 40)),
        (30, 20, (10, 10)),
    ]
    l_shape = next(crop for crop, x, _ in parts if x == 10)
    assert l_shape[10:20, 20:30, 3].max() == 0
    assert int((l_shape[..., 3] > 0).sum()) == 40 * 5 + 5 * 35


def square_sticker() -> np.ndarray:
    rgba = np.zeros((40, 40, 4), np.uint8)
    rgba[..., :3] = (0, 0, 255)
    rgba[10:30, 10:30] = (255, 255, 255, 255)
    return rgba


def test_soften_alpha_blurs_edges_and_extends_sticker_color() -> None:
    soft = soften_alpha(square_sticker(), 0.7)

    assert soft[10:30, 10:30, 3].min() == 255
    assert 0 < soft[9, 20, 3] < 255
    assert soft[8, 20, 3] < soft[9, 20, 3]
    assert soft[0:5, 0:5, 3].max() == 0
    assert np.all(soft[9, 20, :3] > 200)


def test_drop_shadow_falls_below_right_and_keeps_sticker() -> None:
    sticker = square_sticker()

    shadowed = add_drop_shadow(sticker, (1, 2), 1.5, 0.4)

    assert np.array_equal(shadowed[12:28, 12:28], sticker[12:28, 12:28])
    below, above = shadowed[31, 20], shadowed[8, 20]
    assert below[3] > above[3]
    assert below[3] > 0
    assert below[:3].max() < 60
