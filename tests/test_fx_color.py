import numpy as np
import pytest

from coverstamp.fx.color import LabStats, bgr_to_hex, hex_to_bgr, lab_stats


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
