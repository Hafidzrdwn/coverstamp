import math

import cv2
import numpy as np

from coverstamp.fx.compose import alpha_over

# RANSAC fits two of the three anchors exactly and could pick a different pair every frame;
# a threshold this large keeps all three, so the refinement step returns the least-squares fit.
ALL_POINTS_THRESHOLD = 1e6


def similarity_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(src, np.float32),
        np.asarray(dst, np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=ALL_POINTS_THRESHOLD,
    )
    return matrix


def paste_affine(dst: np.ndarray, rgba: np.ndarray, matrix: np.ndarray) -> None:
    height, width = rgba.shape[:2]
    corners = np.array([[0, 0], [width, 0], [0, height], [width, height]], np.float64)
    mapped = corners @ matrix[:, :2].T + matrix[:, 2]
    x0 = max(0, math.floor(mapped[:, 0].min()))
    y0 = max(0, math.floor(mapped[:, 1].min()))
    x1 = min(dst.shape[1], math.ceil(mapped[:, 0].max()))
    y1 = min(dst.shape[0], math.ceil(mapped[:, 1].max()))
    if x1 <= x0 or y1 <= y0:
        return
    local = np.array(matrix, np.float64)
    local[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    # Color and alpha are warped apart so edge pixels blend with the element, not with black.
    color = cv2.warpAffine(
        np.ascontiguousarray(rgba[..., :3]), local, size, borderMode=cv2.BORDER_REPLICATE
    )
    alpha = cv2.warpAffine(
        np.ascontiguousarray(rgba[..., 3]), local, size, borderMode=cv2.BORDER_CONSTANT
    )
    region = dst[y0:y1, x0:x1]
    region[:] = alpha_over(region, color, alpha.astype(np.float32) / 255.0)


def delaunay_triangles(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float32)
    x0, y0 = np.floor(points.min(axis=0)) - 1
    x1, y1 = np.ceil(points.max(axis=0)) + 1
    subdivision = cv2.Subdiv2D((int(x0), int(y0), int(x1 - x0) + 1, int(y1 - y0) + 1))
    for x, y in points:
        subdivision.insert((float(x), float(y)))
    corners = subdivision.getTriangleList().reshape(-1, 3, 2)
    distances = np.linalg.norm(corners[:, :, None, :] - points[None, None, :, :], axis=3)
    indices = distances.argmin(axis=2)
    exact = distances.min(axis=2).max(axis=1) < 0.5
    return indices[exact].astype(np.int32)


def barycentric_anchor(
    point: np.ndarray, points: np.ndarray, triangles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    corners = np.asarray(points, np.float64)[triangles]
    origin, edge_b, edge_c = (
        corners[:, 0],
        corners[:, 1] - corners[:, 0],
        corners[:, 2] - corners[:, 0],
    )
    offset = np.asarray(point, np.float64) - origin
    det = edge_b[:, 0] * edge_c[:, 1] - edge_b[:, 1] * edge_c[:, 0]
    det = np.where(np.abs(det) < 1e-9, np.nan, det)
    weight_b = (offset[:, 0] * edge_c[:, 1] - offset[:, 1] * edge_c[:, 0]) / det
    weight_c = (edge_b[:, 0] * offset[:, 1] - edge_b[:, 1] * offset[:, 0]) / det
    weights = np.stack([1.0 - weight_b - weight_c, weight_b, weight_c], axis=1)
    # Inside a triangle every weight is >= 0; outside all of them, the least negative is nearest.
    best = int(np.nanargmax(weights.min(axis=1)))
    return triangles[best], weights[best].astype(np.float32)


def pull_inside(
    point: np.ndarray, polygon: np.ndarray, center: np.ndarray, max_radius: float
) -> np.ndarray:
    point, center = np.asarray(point, np.float64), np.asarray(center, np.float64)
    direction = point - center
    distance = float(np.hypot(*direction))
    if distance < 1e-9:
        return point.astype(np.float32)
    starts = np.asarray(polygon, np.float64)
    edges = np.roll(starts, -1, axis=0) - starts
    offsets = starts - center
    cross = direction[0] * edges[:, 1] - direction[1] * edges[:, 0]
    safe = np.where(np.abs(cross) < 1e-12, np.nan, cross)
    along_ray = (offsets[:, 0] * edges[:, 1] - offsets[:, 1] * edges[:, 0]) / safe
    along_edge = (offsets[:, 0] * direction[1] - offsets[:, 1] * direction[0]) / safe
    hits = along_ray[(along_ray > 0) & (along_edge >= 0) & (along_edge <= 1)]
    if hits.size == 0:
        return point.astype(np.float32)
    limit = max_radius * float(hits.min())
    return (center + direction * min(1.0, limit)).astype(np.float32)


def warp_sprite(
    rgba: np.ndarray, linear: np.ndarray, pivot: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = rgba.shape[:2]
    corners = np.array([[0, 0], [width, 0], [0, height], [width, height]], np.float64) - pivot
    mapped = corners @ np.asarray(linear, np.float64).T
    low, high = np.floor(mapped.min(axis=0)), np.ceil(mapped.max(axis=0))
    size = (int(high[0] - low[0]), int(high[1] - low[1]))
    matrix = np.hstack([linear, (-(linear @ pivot) - low)[:, None]])
    color = cv2.warpAffine(
        np.ascontiguousarray(rgba[..., :3]), matrix, size, borderMode=cv2.BORDER_REPLICATE
    )
    alpha = cv2.warpAffine(
        np.ascontiguousarray(rgba[..., 3]), matrix, size, borderMode=cv2.BORDER_CONSTANT
    )
    return color, alpha.astype(np.float32) / 255.0, (-low).astype(np.float32)
