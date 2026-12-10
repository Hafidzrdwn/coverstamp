from enum import Enum


class TriggerMode(Enum):
    TIMER = "timer"
    PINCH = "pinch"


class TimerTrigger:
    def __init__(self, interval_s: float = 4.0, first_delay_s: float = 1.5) -> None:
        self.interval_s = interval_s
        self.first_delay_s = first_delay_s
        self._due: float | None = None

    def start(self, t: float) -> None:
        self._due = t + self.first_delay_s

    def stop(self) -> None:
        self._due = None

    def should_stamp(self, t: float, box_valid: bool) -> bool:
        if self._due is None or t < self._due or not box_valid:
            return False
        self._due = t + self.interval_s
        return True

    def time_to_next(self, t: float) -> float | None:
        if self._due is None:
            return None
        return max(0.0, self._due - t)


class PinchTrigger:
    def __init__(self, cooldown_s: float = 1.0) -> None:
        self.cooldown_s = cooldown_s
        self._last_stamp_t: float | None = None

    def should_stamp(self, t: float, pinched: bool, box_valid: bool) -> bool:
        if not (pinched and box_valid):
            return False
        if self._last_stamp_t is not None and t - self._last_stamp_t < self.cooldown_s:
            return False
        self._last_stamp_t = t
        return True
