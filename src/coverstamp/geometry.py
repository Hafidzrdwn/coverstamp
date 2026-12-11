from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def x1(self) -> int:
        return self.x + self.w

    @property
    def y1(self) -> int:
        return self.y + self.h

    def clip(self, frame_w: int, frame_h: int) -> "Rect | None":
        x0, y0 = max(self.x, 0), max(self.y, 0)
        x1, y1 = min(self.x1, frame_w), min(self.y1, frame_h)
        if x1 <= x0 or y1 <= y0:
            return None
        return Rect(x0, y0, x1 - x0, y1 - y0)

    def sub(self, box_norm: tuple[float, float, float, float]) -> "Rect":
        left, top, right, bottom = box_norm
        x0 = self.x + round(left * self.w)
        y0 = self.y + round(top * self.h)
        x1 = self.x + round(right * self.w)
        y1 = self.y + round(bottom * self.h)
        return Rect(x0, y0, x1 - x0, y1 - y0)


def rect_from_corners(x0: float, y0: float, x1: float, y1: float) -> Rect:
    left, top = round(x0), round(y0)
    return Rect(left, top, round(x1) - left, round(y1) - top)


def pad_box(
    box: tuple[float, float, float, float], pad: float = 0.006
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    return max(0.0, x0 - pad), max(0.0, y0 - pad), min(1.0, x1 + pad), min(1.0, y1 + pad)


def cover_fit(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Rect:
    scale = min(src_w / dst_w, src_h / dst_h)
    crop_w, crop_h = round(dst_w * scale), round(dst_h * scale)
    return Rect((src_w - crop_w) // 2, (src_h - crop_h) // 2, crop_w, crop_h)


def overlay_rect(
    box: tuple[float, float, float, float],
    cover_size: tuple[int, int],
    display_size: tuple[int, int],
) -> Rect:
    x0, y0, x1, y1 = box
    cover_w, cover_h = cover_size
    display_w, display_h = display_size
    scale = min(display_w / cover_w, display_h / cover_h)
    w = (x1 - x0) * cover_w * scale
    h = (y1 - y0) * cover_h * scale
    x = _anchored_start(x0, x1, display_w, w)
    y = _anchored_start(y0, y1, display_h, h)
    return Rect(round(x), round(y), round(w), round(h))


def _anchored_start(start: float, end: float, display_len: int, size: float) -> float:
    center = (start + end) / 2
    if center < 0.4:
        return start * display_len
    if center > 0.6:
        return end * display_len - size
    return center * display_len - size / 2


def center_rect(frame_w: int, frame_h: int, frac: float) -> Rect:
    w, h = round(frame_w * frac), round(frame_h * frac)
    return Rect((frame_w - w) // 2, (frame_h - h) // 2, w, h)


def is_covered(rect: Rect, others: Sequence[Rect]) -> bool:
    xs = sorted(
        {
            rect.x,
            rect.x1,
            *(_clamp(o.x, rect.x, rect.x1) for o in others),
            *(_clamp(o.x1, rect.x, rect.x1) for o in others),
        }
    )
    ys = sorted(
        {
            rect.y,
            rect.y1,
            *(_clamp(o.y, rect.y, rect.y1) for o in others),
            *(_clamp(o.y1, rect.y, rect.y1) for o in others),
        }
    )
    for x0, x1 in pairwise(xs):
        for y0, y1 in pairwise(ys):
            if not any(o.x <= x0 and x1 <= o.x1 and o.y <= y0 and y1 <= o.y1 for o in others):
                return False
    return True


def _clamp(value: int, low: int, high: int) -> int:
    return min(max(value, low), high)
