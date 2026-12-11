from coverstamp.geometry import Rect
from coverstamp.stack import CoverStack

ORDER = ["c1", "c2", "c4", "c8", "c3", "c5", "c6", "c7"]
RECT = Rect(100, 100, 400, 300)


def test_stamps_follow_order() -> None:
    stack = CoverStack(ORDER)

    stamped = [stack.stamp(RECT, float(i)) for i in range(8)]

    assert [cover.cover_id for cover in stamped] == ORDER


def test_ninth_stamp_is_refused() -> None:
    stack = CoverStack(ORDER)
    for i in range(8):
        stack.stamp(RECT, float(i))

    assert stack.is_full
    assert stack.stamp(RECT, 9.0) is None
    assert stack.next_cover_id is None
    assert len(stack.items) == 8


def test_reset_starts_from_first_cover() -> None:
    stack = CoverStack(ORDER)
    stack.stamp(RECT, 0.0)
    stack.stamp(RECT, 1.0)

    stack.reset()

    assert stack.next_cover_id == "c1"
    assert stack.items == []
    assert not stack.is_full


def test_newest_item_is_last() -> None:
    stack = CoverStack(ORDER)
    stack.stamp(RECT, 0.0)
    newest = stack.stamp(Rect(10, 20, 30, 40), 1.0)

    assert stack.items[-1] is newest
    assert newest.rect == Rect(10, 20, 30, 40)
    assert newest.stamped_at == 1.0
    assert newest.state == {}


def test_upcoming_ids_include_the_next_cover() -> None:
    stack = CoverStack(["c1", "c2", "c3"])
    assert stack.upcoming_ids() == ["c1"]

    stack.stamp(Rect(0, 0, 100, 100), 0.0)

    assert stack.upcoming_ids() == ["c1", "c2"]


def test_upcoming_ids_of_full_stack_are_the_stamped_ones() -> None:
    stack = CoverStack(["c1", "c2"])
    for t in (0.0, 1.0):
        stack.stamp(Rect(0, 0, 100, 100), t)

    assert stack.upcoming_ids() == ["c1", "c2"]
