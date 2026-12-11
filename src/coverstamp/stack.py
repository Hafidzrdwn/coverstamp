from dataclasses import dataclass, field
from typing import Any

from coverstamp.geometry import Rect


@dataclass
class StampedCover:
    cover_id: str
    rect: Rect
    stamped_at: float
    state: dict[str, Any] = field(default_factory=dict)


class CoverStack:
    def __init__(self, order: list[str]) -> None:
        self.order = list(order)
        self.items: list[StampedCover] = []

    @property
    def is_full(self) -> bool:
        return len(self.items) >= len(self.order)

    @property
    def next_cover_id(self) -> str | None:
        if self.is_full:
            return None
        return self.order[len(self.items)]

    def upcoming_ids(self) -> list[str]:
        ids = [cover.cover_id for cover in self.items]
        if self.next_cover_id is not None:
            ids.append(self.next_cover_id)
        return ids

    def stamp(self, rect: Rect, t: float) -> StampedCover | None:
        cover_id = self.next_cover_id
        if cover_id is None:
            return None
        cover = StampedCover(cover_id=cover_id, rect=rect, stamped_at=t)
        self.items.append(cover)
        return cover

    def reset(self) -> None:
        self.items.clear()
