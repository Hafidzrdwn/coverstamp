import numpy as np

from coverstamp.geometry import Rect
from coverstamp.smoothing import BoxHold, BoxSmoother, OneEuroFilter, PointsSmoother

DT = 1 / 30


def test_constant_input_passes_through_exactly() -> None:
    smoother = OneEuroFilter(min_cutoff=1.0, beta=0.01)

    outputs = [smoother(i * DT, 42.5) for i in range(30)]

    assert outputs == [42.5] * 30


def test_jump_is_smoothed() -> None:
    smoother = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    for i in range(10):
        smoother(i * DT, 0.0)

    after_jump = smoother(10 * DT, 100.0)

    assert 0.0 < after_jump < 100.0


def test_reset_forgets_history() -> None:
    smoother = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    smoother(0.0, 0.0)
    smoother.reset()

    assert smoother(DT, 100.0) == 100.0


def test_box_smoother_passes_none_through() -> None:
    assert BoxSmoother(1.0, 0.01, 0.3).update(0.0, None) is None


def test_box_smoother_constant_rect_is_unchanged() -> None:
    smoother = BoxSmoother(1.0, 0.01, 0.3)
    rect = Rect(100, 120, 400, 300)

    results = [smoother.update(i * DT, rect) for i in range(10)]

    assert results == [rect] * 10


def test_box_smoother_resets_after_long_loss() -> None:
    smoother = BoxSmoother(1.0, 0.01, 0.3)
    for i in range(10):
        smoother.update(i * DT, Rect(100, 100, 200, 200))
    last_seen = 9 * DT
    smoother.update(last_seen + 0.2, None)
    new_rect = Rect(700, 300, 300, 250)

    assert smoother.update(last_seen + 0.5, new_rect) == new_rect


def test_box_smoother_keeps_smoothing_after_short_loss() -> None:
    smoother = BoxSmoother(1.0, 0.01, 0.3)
    for i in range(10):
        smoother.update(i * DT, Rect(100, 100, 200, 200))
    smoother.update(10 * DT, None)
    new_rect = Rect(700, 300, 300, 250)

    assert smoother.update(11 * DT, new_rect) != new_rect


def test_box_hold_passes_fresh_rect_through() -> None:
    rect = Rect(100, 100, 300, 200)

    assert BoxHold(0.3).update(0.0, rect) == rect


def test_box_hold_starts_empty() -> None:
    assert BoxHold(0.3).update(0.0, None) is None


def test_box_hold_keeps_last_rect_during_short_loss() -> None:
    hold = BoxHold(0.3)
    rect = Rect(100, 100, 300, 200)
    hold.update(1.0, rect)

    assert hold.update(1.25, None) == rect


def test_box_hold_drops_rect_after_hold_time() -> None:
    hold = BoxHold(0.3)
    hold.update(1.0, Rect(100, 100, 300, 200))

    assert hold.update(1.35, None) is None


def test_box_hold_restarts_from_latest_fresh_rect() -> None:
    hold = BoxHold(0.3)
    hold.update(1.0, Rect(100, 100, 300, 200))
    newer = Rect(200, 150, 300, 200)
    hold.update(1.2, newer)

    assert hold.update(1.45, None) == newer


def test_points_smoother_first_update_passes_through() -> None:
    points = np.array([[10.0, 20.0], [30.0, 40.0]])

    assert np.array_equal(PointsSmoother(1.0, 0.01, 0.3).update(0.0, points), points)


def test_points_smoother_smooths_every_coordinate() -> None:
    smoother = PointsSmoother(1.0, 0.01, 0.3)
    for i in range(10):
        smoother.update(i * DT, np.zeros((3, 2)))

    out = smoother.update(10 * DT, np.full((3, 2), 100.0))

    assert np.all((out > 0.0) & (out < 100.0))


def test_points_smoother_restarts_after_face_is_lost() -> None:
    smoother = PointsSmoother(1.0, 0.01, 0.3)
    smoother.update(0.0, np.zeros((3, 2)))

    assert smoother.update(DT, None) is None
    assert np.array_equal(smoother.update(1.0, np.full((3, 2), 50.0)), np.full((3, 2), 50.0))
