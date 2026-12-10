from coverstamp.geometry import Rect
from coverstamp.smoothing import BoxSmoother, OneEuroFilter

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
