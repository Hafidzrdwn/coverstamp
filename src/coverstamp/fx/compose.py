import math

import cv2
import numpy as np

from coverstamp.geometry import Rect

# A wide blur has no detail finer than ~2 px of sigma, so it can run on a smaller copy.
FEATHER_DETAIL_SIGMA = 2.0


def alpha_over(dst: np.ndarray, src: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    weight = np.ascontiguousarray(alpha.reshape(dst.shape[:2]), dtype=np.float32)
    return cv2.blendLinear(dst, src, 1.0 - weight, weight)


def paste(
    dst: np.ndarray, src: np.ndarray, x: int, y: int, alpha: np.ndarray | None = None
) -> None:
    src_h, src_w = src.shape[:2]
    visible = Rect(x, y, src_w, src_h).clip(dst.shape[1], dst.shape[0])
    if visible is None:
        return
    sx, sy = visible.x - x, visible.y - y
    src_part = src[sy : sy + visible.h, sx : sx + visible.w]
    dst_part = dst[visible.y : visible.y1, visible.x : visible.x1]
    if alpha is None:
        dst_part[:] = src_part
    else:
        alpha_part = alpha[sy : sy + visible.h, sx : sx + visible.w]
        dst_part[:] = alpha_over(dst_part, src_part, alpha_part)


def feather(mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return mask.copy()
    scale = max(1, int(sigma // FEATHER_DETAIL_SIGMA))
    if scale == 1:
        return np.clip(cv2.GaussianBlur(mask, (0, 0), sigma), 0.0, 1.0)
    height, width = mask.shape[:2]
    border = scale * math.ceil(3 * sigma / scale)
    padded = cv2.copyMakeBorder(mask, border, border, border, border, cv2.BORDER_REFLECT_101)
    padded_h, padded_w = padded.shape[:2]
    small_size = (max(1, padded_w // scale), max(1, padded_h // scale))
    small = cv2.resize(padded, small_size, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), sigma / scale)
    full = cv2.resize(blurred, (padded_w, padded_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(full[border : border + height, border : border + width], 0.0, 1.0)


def inner_feather(mask: np.ndarray, sigma: float) -> np.ndarray:
    # Keeps the whole soft edge inside the mask, so camera background never leaks out as a halo.
    return np.clip(2.0 * feather(mask, sigma) - 1.0, 0.0, 1.0)
