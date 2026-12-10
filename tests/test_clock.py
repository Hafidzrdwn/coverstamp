from coverstamp.tracking.clock import MonotonicMs


def test_same_time_still_increases() -> None:
    clock = MonotonicMs()

    first = clock.next(1.0)

    assert clock.next(1.0) > first


def test_converts_seconds_to_milliseconds() -> None:
    assert MonotonicMs().next(1.5) == 1500


def test_going_back_in_time_still_increases() -> None:
    clock = MonotonicMs()
    first = clock.next(2.0)

    assert clock.next(1.0) == first + 1
