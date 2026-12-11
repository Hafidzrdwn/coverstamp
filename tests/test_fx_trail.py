import numpy as np
import pytest

from coverstamp.fx.trail import GhostTrail


def full(value: float, shape: tuple[int, int] = (4, 6)) -> np.ndarray:
    return np.full(shape, value, np.float32)


def test_trail_decays_each_frame() -> None:
    trail = GhostTrail(decay=0.90)
    trail.update(full(1.0))

    for _ in range(3):
        ghost = trail.update(full(0.0))

    assert ghost == pytest.approx(full(0.9**3), abs=1e-6)


def test_trail_takes_stronger_new_mask() -> None:
    trail = GhostTrail(decay=0.90)
    trail.update(full(0.3))

    assert trail.update(full(0.5)) == pytest.approx(full(0.5))


def test_trail_keeps_decayed_ghost_over_weaker_mask() -> None:
    trail = GhostTrail(decay=0.90)
    trail.update(full(1.0))

    assert trail.update(full(0.2)) == pytest.approx(full(0.9))


def test_reset_forgets_ghost() -> None:
    trail = GhostTrail(decay=0.90)
    trail.update(full(1.0))
    trail.reset()

    assert trail.update(full(0.0)) == pytest.approx(full(0.0))


def test_new_mask_size_starts_fresh() -> None:
    trail = GhostTrail(decay=0.90)
    trail.update(full(1.0, (4, 6)))

    assert trail.update(full(0.0, (5, 7))) == pytest.approx(full(0.0, (5, 7)))
