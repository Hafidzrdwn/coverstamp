import numpy as np

from coverstamp.fx.fill import normalized_fill


def test_fill_restores_gradient_under_hole() -> None:
    ramp = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    img = np.dstack([ramp, ramp, ramp])
    keep = np.ones((256, 256), np.float32)
    keep[108:148, 108:148] = 0
    damaged = img.copy()
    damaged[108:148, 108:148] = 0

    filled = normalized_fill(damaged, keep)

    assert abs(float(filled[128, 128, 0]) - 128) <= 3


def test_fill_keeps_known_pixels() -> None:
    img = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    keep = np.ones((64, 64), np.float32)
    keep[20:30, 20:30] = 0

    filled = normalized_fill(img, keep)

    assert np.array_equal(filled[keep > 0], img[keep > 0].astype(np.float32))
