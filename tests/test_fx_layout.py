import cv2
import numpy as np
import pytest

from coverstamp.fx.layout import spread_stickers

ROOM_SHAPE = (200, 260)
ROOM = (slice(20, 180), slice(20, 240))


def open_room() -> np.ndarray:
    room = np.zeros(ROOM_SHAPE, np.uint8)
    room[ROOM] = 1
    return room


def clump(count: int) -> np.ndarray:
    rng = np.random.default_rng(4)
    return np.float32((40.0, 40.0)) + rng.uniform(-3, 3, (count, 2)).astype(np.float32)


def clearance(room: np.ndarray, centers: np.ndarray) -> np.ndarray:
    inside = cv2.distanceTransform(room, cv2.DIST_L2, 5)
    cols, rows = np.round(centers).astype(int).T
    return inside[rows, cols]


def test_stickers_stay_in_the_room_with_their_whole_reach() -> None:
    radii = np.full(12, 8.0, np.float32)
    reach = np.full(12, 11.0, np.float32)

    centers = spread_stickers(clump(12), radii, reach, open_room(), gap=4.0)

    assert np.all(clearance(open_room(), centers) >= reach - 1.0)


def test_stickers_keep_a_gap_between_them() -> None:
    radii = np.float32([14, 10, 8, 8, 6, 6, 5, 5, 4, 4])

    centers = spread_stickers(clump(10), radii, radii, open_room(), gap=4.0)

    distance = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    needed = radii[:, None] + radii[None] + 4.0
    apart = ~np.eye(len(radii), dtype=bool)
    assert np.all(distance[apart] >= needed[apart] - 0.5)


def test_clumped_stickers_spread_over_the_whole_room() -> None:
    radii = np.full(12, 6.0, np.float32)

    centers = spread_stickers(clump(12), radii, radii, open_room(), gap=2.0)

    assert np.ptp(centers[:, 0]) > 0.6 * 220
    assert np.ptp(centers[:, 1]) > 0.6 * 160
    assert centers.mean(axis=0) == pytest.approx((130.0, 100.0), abs=15.0)


def test_stickers_stay_off_a_hole_in_the_room() -> None:
    room = open_room()
    room[80:120, 100:160] = 0
    radii = np.full(12, 7.0, np.float32)

    centers = spread_stickers(clump(12), radii, radii, room, gap=2.0)

    assert np.all(clearance(room, centers) >= radii - 1.0)


def test_a_sticker_outside_the_room_is_brought_in() -> None:
    centers = spread_stickers(
        np.float32([[5.0, 5.0]]), np.float32([6.0]), np.float32([6.0]), open_room(), gap=2.0
    )

    assert clearance(open_room(), centers)[0] >= 5.0


def test_stickers_starting_on_the_same_spot_are_pulled_apart() -> None:
    radii = np.full(3, 6.0, np.float32)

    centers = spread_stickers(np.full((3, 2), 60.0, np.float32), radii, radii, open_room(), 2.0)

    distance = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    assert distance[~np.eye(3, dtype=bool)].min() >= 14.0 - 0.5


def test_no_stickers_gives_no_centers() -> None:
    empty = np.zeros((0,), np.float32)

    centers = spread_stickers(np.zeros((0, 2), np.float32), empty, empty, open_room(), gap=2.0)

    assert centers.shape == (0, 2)
