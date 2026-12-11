import pytest

from coverstamp.transitions import transition_params


@pytest.mark.parametrize("age", [0.0, 1.0])
def test_hardcut_never_changes_the_cover(age: float) -> None:
    assert transition_params("hardcut", age) == (1.0, 0.0)


def test_punch_starts_large_and_settles() -> None:
    assert transition_params("punch", 0.0) == pytest.approx((1.08, 0.0))
    assert transition_params("punch", 0.16) == (1.0, 0.0)
    assert transition_params("punch", 2.0) == (1.0, 0.0)


def test_punch_shrinks_monotonically_without_flash() -> None:
    params = [transition_params("punch", step * 0.01) for step in range(17)]

    scales = [scale for scale, _ in params]
    assert all(before > after for before, after in zip(scales[:-1], scales[1:], strict=True))
    assert all(flash == 0.0 for _, flash in params)


def test_flash_fades_linearly_without_scaling() -> None:
    assert transition_params("flash", 0.0) == pytest.approx((1.0, 0.8))
    assert transition_params("flash", 0.06)[1] == pytest.approx(0.4, abs=0.01)
    assert transition_params("flash", 0.12) == (1.0, 0.0)
    assert all(transition_params("flash", step * 0.02)[0] == 1.0 for step in range(10))


def test_negative_age_counts_as_just_stamped() -> None:
    assert transition_params("flash", -0.5) == transition_params("flash", 0.0)


def test_unknown_kind_is_rejected() -> None:
    with pytest.raises(ValueError):
        transition_params("wipe", 0.0)
