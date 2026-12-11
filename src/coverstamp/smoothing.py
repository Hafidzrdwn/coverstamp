import math

import numpy as np

from coverstamp.geometry import Rect, rect_from_corners


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._last_t: float | None = None
        self._last_x = 0.0
        self._last_dx = 0.0

    def __call__(self, t: float, x: float) -> float:
        if self._last_t is None:
            self._last_t, self._last_x = t, x
            return x
        dt = t - self._last_t
        if dt <= 0:
            return self._last_x
        dx = (x - self._last_x) / dt
        smoothed_dx = _lerp(self._last_dx, dx, _alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(smoothed_dx)
        smoothed_x = _lerp(self._last_x, x, _alpha(cutoff, dt))
        self._last_t, self._last_x, self._last_dx = t, smoothed_x, smoothed_dx
        return smoothed_x


class BoxSmoother:
    def __init__(self, min_cutoff: float, beta: float, lost_reset_s: float) -> None:
        self.lost_reset_s = lost_reset_s
        self._corner_filters = [OneEuroFilter(min_cutoff, beta) for _ in range(4)]
        self._last_seen_t: float | None = None

    def update(self, t: float, rect: Rect | None) -> Rect | None:
        if self._last_seen_t is not None and t - self._last_seen_t > self.lost_reset_s:
            for corner_filter in self._corner_filters:
                corner_filter.reset()
            self._last_seen_t = None
        if rect is None:
            return None
        self._last_seen_t = t
        corners = (rect.x, rect.y, rect.x1, rect.y1)
        x0, y0, x1, y1 = (f(t, c) for f, c in zip(self._corner_filters, corners, strict=True))
        return rect_from_corners(x0, y0, x1, y1)


class PointsSmoother:
    def __init__(self, min_cutoff: float, beta: float, lost_reset_s: float) -> None:
        self.lost_reset_s = lost_reset_s
        self._filter = OneEuroFilter(min_cutoff, beta)
        self._last_seen_t: float | None = None

    def update(self, t: float, points: np.ndarray | None) -> np.ndarray | None:
        if self._last_seen_t is not None and t - self._last_seen_t > self.lost_reset_s:
            self._filter.reset()
            self._last_seen_t = None
        if points is None:
            return None
        self._last_seen_t = t
        return self._filter(t, points)


class BoxHold:
    def __init__(self, hold_s: float) -> None:
        self.hold_s = hold_s
        self._last_rect: Rect | None = None
        self._last_t = 0.0

    def update(self, t: float, rect: Rect | None) -> Rect | None:
        if rect is not None:
            self._last_rect, self._last_t = rect, t
            return rect
        if self._last_rect is not None and t - self._last_t <= self.hold_s:
            return self._last_rect
        self._last_rect = None
        return None


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def _lerp(previous: float, current: float, alpha: float) -> float:
    return previous + alpha * (current - previous)
