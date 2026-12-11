import numpy as np
import pytest

from coverstamp.fx.texture import (
    GrainTexture,
    add_color_noise,
    add_grain,
    estimate_grain,
    motion_blur,
)


def test_zero_grain_is_identical() -> None:
    img = np.random.default_rng(1).integers(0, 255, (50, 80, 3), dtype=np.uint8)

    assert np.array_equal(add_grain(img, 0.0, GrainTexture(np.random.default_rng(2))), img)


def test_grain_is_mono_and_masked() -> None:
    img = np.full((40, 40, 3), 128, np.uint8)
    mask = np.zeros((40, 40), np.float32)
    mask[:, 20:] = 1

    out = add_grain(img, 10.0, GrainTexture(np.random.default_rng(3)), mask)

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


def test_grain_texture_samples_unit_noise_of_requested_shape() -> None:
    texture = GrainTexture(np.random.default_rng(9))

    sample = texture.sample((120, 200))

    assert sample.shape == (120, 200)
    assert sample.dtype == np.float32
    assert abs(float(sample.std()) - 1.0) < 0.1


def test_grain_texture_changes_every_sample() -> None:
    texture = GrainTexture(np.random.default_rng(10))

    first = texture.sample((60, 80)).copy()
    second = texture.sample((60, 80))

    assert not np.array_equal(first, second)


def test_grain_texture_grows_for_larger_requests() -> None:
    texture = GrainTexture(np.random.default_rng(11))
    texture.sample((10, 10))

    assert texture.sample((300, 500)).shape == (300, 500)


def test_grain_strength_follows_sigma() -> None:
    img = np.full((200, 200, 3), 128, np.uint8)

    out = add_grain(img, 6.0, GrainTexture(np.random.default_rng(12)))

    assert abs(float(out[..., 0].std()) - 6.0) < 0.6


def test_color_noise_differs_per_channel_and_follows_sigma() -> None:
    img = np.full((80, 80, 3), 128, np.uint8)

    out = add_color_noise(img, 10.0, GrainTexture(np.random.default_rng(4))).astype(np.float32)

    assert out.std(axis=(0, 1)) == pytest.approx([10.0, 10.0, 10.0], rel=0.15)
    assert np.abs(out[..., 0] - out[..., 1]).mean() > 5.0


def test_color_noise_respects_mask() -> None:
    img = np.full((40, 40, 3), 128, np.uint8)
    mask = np.zeros((40, 40), np.float32)
    mask[:, :20] = 1.0

    out = add_color_noise(img, 10.0, GrainTexture(np.random.default_rng(4)), mask)

    assert np.array_equal(out[:, 20:], img[:, 20:])
    assert out[:, :20].std() > 5.0


def test_unmasked_grain_is_rounded_scaled_texture_noise() -> None:
    img = np.full((40, 60, 3), 100, np.uint8)

    grained = add_grain(img, 5.0, GrainTexture(np.random.default_rng(4)))

    noise = GrainTexture(np.random.default_rng(4)).sample((40, 60)) * np.float32(5.0)
    expected = img.astype(np.int16) + np.rint(noise).astype(np.int16)[..., None]
    assert np.array_equal(grained, np.clip(expected, 0, 255).astype(np.uint8))
