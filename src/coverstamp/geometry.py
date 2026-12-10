from dataclasses import dataclass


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
