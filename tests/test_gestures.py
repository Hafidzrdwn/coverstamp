import pytest
from helpers import make_hand

from coverstamp.geometry import Rect
from coverstamp.gestures import PinchDetector, anchor_point, box_from_hands, pinch_ratio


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


def test_hands_40px_apart_give_none() -> None:
    hands = [make_hand((600, 300), 100), make_hand((640, 300), 100)]

    assert box_from_hands(hands, 1280, 720) is None


def test_touching_fingertips_give_none() -> None:
    hands = [make_hand((600, 300), 100), make_hand((637, 304), 100)]

    assert box_from_hands(hands, 1280, 720) is None


def test_flat_box_is_stretched_to_min_aspect() -> None:
    hands = [make_hand((300, 300), 100), make_hand((900, 330), 100)]

    assert box_from_hands(hands, 1280, 720, min_aspect=0.5) == Rect(300, 165, 600, 300)


def test_side_by_side_hands_give_a_box() -> None:
    hands = [make_hand((300, 360), 100), make_hand((900, 360), 100)]

    assert box_from_hands(hands, 1280, 720) == Rect(300, 210, 600, 300)


def test_tall_box_is_widened_to_min_aspect() -> None:
    hands = [make_hand((600, 200), 100), make_hand((640, 600), 100)]

    assert box_from_hands(hands, 1280, 720, min_aspect=0.5) == Rect(520, 200, 200, 400)


def test_stretched_box_is_clipped_to_frame() -> None:
    hands = [make_hand((100, 20), 100), make_hand((900, 40), 100)]

    assert box_from_hands(hands, 1280, 720, min_aspect=0.5) == Rect(100, 0, 800, 230)


def test_zero_min_aspect_keeps_flat_box_rejected() -> None:
    hands = [make_hand((300, 300), 100), make_hand((900, 330), 100)]

    assert box_from_hands(hands, 1280, 720, min_aspect=0.0) is None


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


def pinch_at(detector: PinchDetector, t: float, ratio: float) -> bool:
    return detector.update(t, [make_hand((640, 360), 120, pinch_ratio=ratio)])


def test_pinch_held_too_short_does_not_fire() -> None:
    detector = PinchDetector(threshold=0.28, release=0.40, hold_s=0.15)

    fired = [pinch_at(detector, t, 0.2) for t in (0.0, 0.05, 0.10)]

    assert fired == [False, False, False]


def test_pinch_fires_once_after_hold() -> None:
    detector = PinchDetector(threshold=0.28, release=0.40, hold_s=0.15)
    for t in (0.0, 0.05, 0.10):
        pinch_at(detector, t, 0.2)

    assert pinch_at(detector, 0.16, 0.2) is True
    assert pinch_at(detector, 0.30, 0.2) is False
    assert pinch_at(detector, 0.60, 0.2) is False


def test_pinch_needs_full_release_before_firing_again() -> None:
    detector = PinchDetector(threshold=0.28, release=0.40, hold_s=0.15)
    pinch_at(detector, 0.0, 0.2)
    assert pinch_at(detector, 0.16, 0.2) is True

    pinch_at(detector, 0.30, 0.35)
    half_release = [pinch_at(detector, t, 0.2) for t in (0.40, 0.50, 0.60)]
    assert half_release == [False, False, False]

    pinch_at(detector, 0.70, 0.45)
    pinch_at(detector, 0.80, 0.2)
    assert pinch_at(detector, 0.90, 0.2) is False
    assert pinch_at(detector, 0.96, 0.2) is True


def test_pinch_on_either_hand_counts() -> None:
    detector = PinchDetector(threshold=0.28, release=0.40, hold_s=0.15)
    open_hand = make_hand((300, 300), 120, pinch_ratio=0.6)
    pinched_hand = make_hand((900, 400), 120, pinch_ratio=0.2)

    detector.update(0.0, [open_hand, pinched_hand])

    assert detector.update(0.16, [open_hand, pinched_hand]) is True


def test_no_hands_never_fires() -> None:
    detector = PinchDetector(threshold=0.28, release=0.40, hold_s=0.15)

    assert [detector.update(t, []) for t in (0.0, 0.2, 0.4)] == [False, False, False]
