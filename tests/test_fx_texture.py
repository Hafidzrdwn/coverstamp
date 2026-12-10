import numpy as np

from coverstamp.fx.texture import add_grain, estimate_grain, motion_blur


def test_zero_grain_is_identical() -> None:
    img = np.random.default_rng(1).integers(0, 255, (50, 80, 3), dtype=np.uint8)

    assert np.array_equal(add_grain(img, 0.0, np.random.default_rng(2)), img)


def test_grain_is_mono_and_masked() -> None:
    img = np.full((40, 40, 3), 128, np.uint8)
    mask = np.zeros((40, 40), np.float32)
    mask[:, 20:] = 1

    out = add_grain(img, 10.0, np.random.default_rng(3), mask)

    assert np.array_equal(out[:, :20], img[:, :20])
    assert np.array_equal(out[..., 0], out[..., 1])
    assert out[:, 20:].std() > 5


def test_estimate_grain_matches_noise_level() -> None:
    noise = np.random.default_rng(4).normal(0, 8, (256, 256))
    gray = np.clip(128 + noise, 0, 255).astype(np.uint8)
    img = np.dstack([gray, gray, gray])

    assert abs(estimate_grain(img) - 8) <= 1.5


def test_estimate_grain_uses_mask() -> None:
    noise = np.random.default_rng(5).normal(0, 8, (128, 128))
    gray = np.full((128, 128), 128.0)
    gray[:, 64:] += noise[:, 64:]
    img = np.dstack([gray.astype(np.uint8)] * 3)
    left = np.zeros((128, 128), np.float32)
    left[:, :50] = 1

    assert estimate_grain(img, left) < 1


def test_motion_blur_spreads_only_horizontally() -> None:
    img = np.zeros((21, 21, 3), np.uint8)
    img[10, 10] = 255

    out = motion_blur(img, 5)

    assert np.count_nonzero(out[10, :, 0]) == 5
    assert out[9].max() == 0 and out[11].max() == 0


def test_motion_blur_length_one_is_identity() -> None:
    img = np.random.default_rng(8).integers(0, 255, (10, 10, 3), dtype=np.uint8)

    assert np.array_equal(motion_blur(img, 1), img)
