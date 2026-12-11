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


def piecewise_warp(
    rgba: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    triangles: np.ndarray,
    out_shape: tuple[int, int],
) -> np.ndarray:
    out_h, out_w = out_shape
    out = np.zeros((out_h, out_w, 4), np.uint8)
    src_h, src_w = rgba.shape[:2]
    for triangle in triangles:
        src = np.asarray(src_pts[triangle], np.float32)
        dst = np.asarray(dst_pts[triangle], np.float32)
        dx, dy, dw, dh = cv2.boundingRect(dst)
        x0, y0 = max(dx, 0), max(dy, 0)
        x1, y1 = min(dx + dw, out_w), min(dy + dh, out_h)
        if x1 <= x0 or y1 <= y0:
            continue
        sx, sy, sw, sh = cv2.boundingRect(src)
        sx0, sy0 = max(sx, 0), max(sy, 0)
        sx1, sy1 = min(sx + sw, src_w), min(sy + sh, src_h)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        matrix = cv2.getAffineTransform(
            (src - (sx0, sy0)).astype(np.float32), (dst - (x0, y0)).astype(np.float32)
        )
        patch = cv2.warpAffine(
            rgba[sy0:sy1, sx0:sx1],
            matrix,
            (x1 - x0, y1 - y0),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        inside = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(inside, np.round(dst - (x0, y0)).astype(np.int32), 1)
        cv2.copyTo(patch, inside, out[y0:y1, x0:x1])
    return out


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
