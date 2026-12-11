import math

import cv2
import numpy as np

LLOYD_ROUNDS = 40
PUSH_ROUNDS = 200
EDGE_ROUNDS = 8
# Lloyd cells are measured on a grid of about this many room pixels, whatever the face size.
MAX_SAMPLES = 4000
SETTLED_PX = 0.25


def spread_stickers(
    centers: np.ndarray, radii: np.ndarray, reach: np.ndarray, room: np.ndarray, gap: float
) -> np.ndarray:
    centers = np.asarray(centers, np.float64).reshape(-1, 2)
    if len(centers) == 0:
        return centers.astype(np.float32)
    radii = np.asarray(radii, np.float64)
    reach = np.asarray(reach, np.float64)
    depth, slope = _room_depth(room)
    samples = _samples(room)
    centers = _untangle(centers)
    for _ in range(LLOYD_ROUNDS):
        centers = _clear_of_edges(_cell_centroids(samples, centers, radii**2), reach, depth, slope)
    for _ in range(PUSH_ROUNDS):
        pushed = _push_apart(centers, radii, gap)
        if pushed is None:
            break
        centers = _clear_of_edges(pushed, reach, depth, slope)
    return centers.astype(np.float32)


def _room_depth(room: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    room = (room > 0).astype(np.uint8)
    inside = cv2.distanceTransform(room, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - room, cv2.DIST_L2, 5)
    depth = inside - outside
    slope_y, slope_x = np.gradient(cv2.GaussianBlur(depth, (0, 0), 1.0))
    return depth, (slope_x, slope_y)


def _samples(room: np.ndarray) -> np.ndarray:
    step = max(1, math.ceil(math.sqrt(np.count_nonzero(room) / MAX_SAMPLES)))
    rows, cols = np.nonzero(room[::step, ::step])
    return np.stack([cols, rows], axis=1).astype(np.float64) * step


def _untangle(centers: np.ndarray) -> np.ndarray:
    # Stickers starting on the same spot would share one Lloyd cell and never part.
    index = np.arange(len(centers))
    angle = index * np.pi * (3.0 - np.sqrt(5.0))
    return centers + 0.01 * np.sqrt(index)[:, None] * np.stack([np.cos(angle), np.sin(angle)], 1)


def _cell_centroids(samples: np.ndarray, centers: np.ndarray, weights: np.ndarray) -> np.ndarray:
    power = ((samples[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2) - weights[None, :]
    owner = power.argmin(axis=1)
    count = np.bincount(owner, minlength=len(centers))
    total = np.stack(
        [np.bincount(owner, samples[:, axis], minlength=len(centers)) for axis in (0, 1)], axis=1
    )
    moved = centers.copy()
    owned = count > 0
    moved[owned] = total[owned] / count[owned, None]
    return moved


def _clear_of_edges(
    centers: np.ndarray,
    reach: np.ndarray,
    depth: np.ndarray,
    slope: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    height, width = depth.shape
    for _ in range(EDGE_ROUNDS):
        cols = np.clip(np.round(centers[:, 0]).astype(int), 0, width - 1)
        rows = np.clip(np.round(centers[:, 1]).astype(int), 0, height - 1)
        short = reach - depth[rows, cols]
        if short.max() <= 0.0:
            break
        inward = np.stack([slope[0][rows, cols], slope[1][rows, cols]], axis=1)
        inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)
        centers = centers + inward * np.clip(short, 0.0, None)[:, None]
    return centers


def _push_apart(centers: np.ndarray, radii: np.ndarray, gap: float) -> np.ndarray | None:
    offset = centers[:, None, :] - centers[None, :, :]
    distance = np.hypot(offset[..., 0], offset[..., 1])
    np.fill_diagonal(distance, np.inf)
    overlap = np.clip(radii[:, None] + radii[None, :] + gap - distance, 0.0, None)
    if overlap.max() < SETTLED_PX:
        return None
    area = radii**2
    share = area[None, :] / np.maximum(area[:, None] + area[None, :], 1e-9)
    direction = offset / np.maximum(distance, 1e-9)[..., None]
    return centers + (direction * (overlap * share)[..., None]).sum(axis=1)
