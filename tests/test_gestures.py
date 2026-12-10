import pytest
from helpers import make_hand

from coverstamp.geometry import Rect
from coverstamp.gestures import anchor_point, box_from_hands, pinch_ratio


def test_anchor_point_is_midpoint_of_thumb_and_index_tips() -> None:
    hand = make_hand((640, 360), 120)
    hand.landmarks[4] = (100, 200)
    hand.landmarks[8] = (140, 260)

    assert anchor_point(hand) == pytest.approx((120, 230))


def test_box_from_two_hands() -> None:
    hands = [make_hand((300, 200), 100), make_hand((900, 500), 100)]

    assert box_from_hands(hands, 1280, 720) == Rect(300, 200, 600, 300)


def test_crossed_hands_give_same_box() -> None:
    left_top = make_hand((300, 200), 100)
    right_bottom = make_hand((900, 500), 100)

    straight = box_from_hands([left_top, right_bottom], 1280, 720)
    crossed = box_from_hands([right_bottom, left_top], 1280, 720)

    assert straight == crossed


def test_diagonal_the_other_way_gives_same_box() -> None:
    hands = [make_hand((300, 500), 100), make_hand((900, 200), 100)]

    assert box_from_hands(hands, 1280, 720) == Rect(300, 200, 600, 300)


def test_one_hand_gives_none() -> None:
    assert box_from_hands([make_hand((300, 200), 100)], 1280, 720) is None


def test_no_hands_gives_none() -> None:
    assert box_from_hands([], 1280, 720) is None


def test_narrow_box_gives_none() -> None:
    hands = [make_hand((600, 200), 100), make_hand((640, 500), 100)]

    assert box_from_hands(hands, 1280, 720) is None


def test_flat_box_gives_none() -> None:
    hands = [make_hand((300, 300), 100), make_hand((900, 330), 100)]

    assert box_from_hands(hands, 1280, 720) is None


def test_three_hands_use_two_highest_scores() -> None:
    hands = [
        make_hand((300, 200), 100, score=0.9),
        make_hand((50, 50), 100, score=0.3),
        make_hand((900, 500), 100, score=0.8),
    ]

    assert box_from_hands(hands, 1280, 720) == Rect(300, 200, 600, 300)


def test_box_is_clipped_to_frame() -> None:
    hands = [make_hand((-50, 200), 100), make_hand((900, 800), 100)]

    assert box_from_hands(hands, 1280, 720) == Rect(0, 200, 900, 520)


def test_pinch_ratio_matches_synthetic_hand() -> None:
    assert pinch_ratio(make_hand((640, 360), 120, pinch_ratio=0.2)) == pytest.approx(0.2, abs=1e-3)
