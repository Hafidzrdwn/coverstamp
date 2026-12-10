import numpy as np

from coverstamp.fx.compose import alpha_over, feather, paste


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
