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
