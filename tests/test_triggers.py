from coverstamp.triggers import PinchTrigger, TimerTrigger, TriggerMode


def test_trigger_mode_values_match_config() -> None:
    assert TriggerMode("timer") is TriggerMode.TIMER
    assert TriggerMode("pinch") is TriggerMode.PINCH


def test_timer_first_stamp_after_first_delay() -> None:
    timer = TimerTrigger(interval_s=4.0, first_delay_s=1.5)
    timer.start(0.0)

    assert timer.should_stamp(1.4, True) is False
    assert timer.should_stamp(1.5, True) is True


def test_timer_next_stamp_after_interval() -> None:
    timer = TimerTrigger(interval_s=4.0, first_delay_s=1.5)
    timer.start(0.0)
    timer.should_stamp(1.5, True)

    assert timer.should_stamp(5.4, True) is False
    assert timer.should_stamp(5.5, True) is True


def test_timer_waits_for_valid_box_when_due() -> None:
    timer = TimerTrigger(interval_s=4.0, first_delay_s=1.5)
    timer.start(0.0)

    assert timer.should_stamp(1.6, False) is False
    assert timer.time_to_next(1.6) == 0.0
    assert timer.should_stamp(2.0, True) is True
    assert timer.time_to_next(2.0) == 4.0
    assert timer.should_stamp(5.9, True) is False
    assert timer.should_stamp(6.0, True) is True


def test_timer_time_to_next_counts_down() -> None:
    timer = TimerTrigger(interval_s=4.0, first_delay_s=1.5)
    timer.start(10.0)

    assert timer.time_to_next(10.5) == 1.0


def test_stopped_timer_never_stamps() -> None:
    timer = TimerTrigger(interval_s=4.0, first_delay_s=1.5)
    timer.start(0.0)
    timer.stop()

    assert timer.time_to_next(2.0) is None
    assert not any(timer.should_stamp(t, True) for t in (1.5, 5.5, 100.0))


def test_timer_before_start_never_stamps() -> None:
    timer = TimerTrigger(interval_s=4.0, first_delay_s=1.5)

    assert timer.time_to_next(5.0) is None
    assert timer.should_stamp(5.0, True) is False


def test_pinch_trigger_respects_cooldown() -> None:
    trigger = PinchTrigger(cooldown_s=1.0)

    assert trigger.should_stamp(0.0, True, True) is True
    assert trigger.should_stamp(0.5, True, True) is False
    assert trigger.should_stamp(1.1, True, True) is True


def test_pinch_trigger_needs_valid_box() -> None:
    assert PinchTrigger(cooldown_s=1.0).should_stamp(0.0, True, False) is False


def test_pinch_trigger_needs_pinch() -> None:
    assert PinchTrigger(cooldown_s=1.0).should_stamp(0.0, False, True) is False
