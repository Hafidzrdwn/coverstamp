import cv2
import numpy as np
import pytest

from coverstamp.fx.color import (
    LabStats,
    bgr_to_hex,
    color_transfer,
    contrast,
    duotone,
    hex_to_bgr,
    lab_stats,
    stretch_levels,
)


def test_hex_to_bgr() -> None:
    assert hex_to_bgr("#39FF14") == (20, 255, 57)


def test_hex_to_bgr_accepts_lowercase_without_hash() -> None:
    assert hex_to_bgr("39ff14") == (20, 255, 57)


def test_bgr_to_hex_round_trip() -> None:
    assert bgr_to_hex((20, 255, 57)) == "#39FF14"


def test_lab_stats_of_flat_color() -> None:
    img = np.full((10, 10, 3), 255, np.uint8)

    stats = lab_stats(img)

    assert stats.mean[0] == pytest.approx(100, abs=0.5)
    assert stats.std == pytest.approx((0, 0, 0), abs=1e-3)


def test_lab_stats_respects_mask() -> None:
    img = np.zeros((10, 10, 3), np.uint8)
    img[:, 5:] = 255
    mask = np.zeros((10, 10), np.float32)
    mask[:, 5:] = 1

    assert lab_stats(img, mask).mean[0] == pytest.approx(100, abs=0.5)


def test_lab_stats_dict_round_trip() -> None:
    stats = LabStats(mean=(50.0, 1.0, -2.0), std=(10.0, 3.0, 4.0))

    assert LabStats.from_dict(stats.to_dict()) == stats


def noisy_image() -> np.ndarray:
    rng = np.random.default_rng(7)
    base = np.array([90, 120, 160], np.float32)
    return np.clip(base + rng.normal(0, 20, (64, 64, 3)), 0, 255).astype(np.uint8)


def test_color_transfer_to_own_stats_changes_little() -> None:
    img = noisy_image()

    out = color_transfer(img, lab_stats(img), 1.0)

    assert np.abs(out.astype(int) - img.astype(int)).mean() < 2


def test_color_transfer_reaches_target_mean() -> None:
    target = LabStats(mean=(60.0, 15.0, -10.0), std=(12.0, 6.0, 6.0))

    out = color_transfer(noisy_image(), target, 1.0)

    assert lab_stats(out).mean == pytest.approx(target.mean, abs=2)


def test_color_transfer_zero_strength_is_identity() -> None:
    img = noisy_image()
    target = LabStats(mean=(60.0, 15.0, -10.0), std=(12.0, 6.0, 6.0))

    assert np.abs(color_transfer(img, target, 0.0).astype(int) - img).max() <= 1


def test_color_transfer_uses_mask_for_source_stats() -> None:
    img = np.zeros((10, 10, 3), np.uint8)
    img[:, 5:] = 128
    mask = np.zeros((10, 10), np.float32)
    mask[:, 5:] = 1
    gray = lab_stats(img[:, 5:])

    out = color_transfer(img, gray, 1.0, mask)

    assert np.abs(out[:, 5:].astype(int) - 128).max() <= 1


def test_duotone_maps_black_and_white_to_ends() -> None:
    black = np.zeros((4, 4, 3), np.uint8)
    white = np.full((4, 4, 3), 255, np.uint8)

    assert tuple(duotone(black, "#0B0909", "#DE2127", 1.4)[0, 0]) == hex_to_bgr("#0B0909")
    assert tuple(duotone(white, "#0B0909", "#DE2127", 1.4)[0, 0]) == hex_to_bgr("#DE2127")


def test_duotone_gamma_darkens_midtones() -> None:
    gray = np.full((2, 2, 3), 128, np.uint8)

    plain = duotone(gray, "#000000", "#FFFFFF", 1.0)
    darker = duotone(gray, "#000000", "#FFFFFF", 1.4)

    assert int(darker[0, 0, 0]) < int(plain[0, 0, 0])


def test_stretch_levels_spans_full_range_inside_mask() -> None:
    gray = np.tile(np.linspace(40, 100, 50, dtype=np.float32), (10, 1)).astype(np.uint8)
    img = np.dstack([gray, gray, gray])
    mask = np.ones((10, 50), np.float32)

    out = stretch_levels(img, mask, 5.0, 95.0)

    assert out.shape == (10, 50)
    assert out.min() == 0 and out.max() == 255


def test_stretch_levels_reads_percentiles_from_mask_only() -> None:
    img = np.full((10, 20, 3), 250, np.uint8)
    img[:, :10] = np.linspace(40, 100, 10, dtype=np.float32).astype(np.uint8)[None, :, None]
    mask = np.zeros((10, 20), np.float32)
    mask[:, :10] = 1

    out = stretch_levels(img, mask, 5.0, 95.0)

    assert out[:, 9].min() >= 240
    assert out[:, 0].max() <= 15


def test_duotone_accepts_single_channel_luminance() -> None:
    gray = np.tile(np.arange(256, dtype=np.uint8), (2, 1))
    bgr = np.dstack([gray, gray, gray])

    assert np.array_equal(
        duotone(gray, "#0B0909", "#DE2127", 1.4), duotone(bgr, "#0B0909", "#DE2127", 1.4)
    )


def lightness(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)


def test_contrast_spreads_lightness_around_mask_mean() -> None:
    img = np.full((20, 20, 3), 90, np.uint8)
    img[:, 10:] = 150
    mask = np.ones((20, 20), np.float32)

    out = contrast(img, 1.5, mask)

    assert lightness(out).std() == pytest.approx(1.5 * lightness(img).std(), rel=0.05)
    assert lightness(out).mean() == pytest.approx(lightness(img).mean(), abs=1.5)


def test_contrast_pivots_on_mask_only() -> None:
    img = np.full((20, 20, 3), 120, np.uint8)
    img[:, 10:] = 250
    mask = np.zeros((20, 20), np.float32)
    mask[:, :10] = 1.0

    out = contrast(img, 2.0, mask)

    assert np.abs(out[:, :10].astype(int) - 120).max() <= 2


def test_contrast_keeps_color() -> None:
    img = noisy_image()

    out = contrast(img, 1.5)

    before = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 1:].astype(np.float32)
    after = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)[..., 1:].astype(np.float32)
    assert np.abs(after.mean(axis=(0, 1)) - before.mean(axis=(0, 1))).max() < 2.0
