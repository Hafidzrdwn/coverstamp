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


Part = tuple[np.ndarray, int, int]


def split_touching_parts(rgba: np.ndarray, erode_px: int, min_area: int) -> list[Part]:
    opaque = rgba[..., 3] > 0
    if not opaque.any():
        return []
    seeds = _part_seeds(opaque, erode_px, min_area)
    background = int(seeds.max()) + 1
    markers = np.where(opaque, seeds, background).astype(np.int32)
    labels = cv2.watershed(np.ascontiguousarray(rgba[..., :3]), markers)
    labels = np.where(opaque & (labels > 0) & (labels < background), labels, 0)
    seams = opaque & (labels == 0)
    if seams.any():
        grown = cv2.dilate(labels.astype(np.float32), np.ones((3, 3), np.uint8))
        labels[seams] = grown[seams].astype(labels.dtype)
    return _crop_labels(rgba, labels, min_area)


def _part_seeds(opaque: np.ndarray, erode_px: int, min_area: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    core = cv2.erode(opaque.astype(np.uint8), kernel)
    count, cores, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    big_enough = stats[:, cv2.CC_STAT_AREA] >= min_area
    big_enough[0] = False
    renumber = np.zeros(count, np.int32)
    renumber[big_enough] = np.arange(1, int(big_enough.sum()) + 1)
    seeds = renumber[cores]
    _, pieces = cv2.connectedComponents(opaque.astype(np.uint8), connectivity=8)
    unseeded = opaque & ~np.isin(pieces, np.unique(pieces[seeds > 0]))
    seeds[unseeded] = pieces[unseeded] + int(seeds.max())
    return seeds


def _crop_labels(rgba: np.ndarray, labels: np.ndarray, min_area: int) -> list[Part]:
    parts = []
    for index in np.unique(labels[labels > 0]):
        rows, cols = np.nonzero(labels == index)
        if len(rows) < min_area:
            continue
        x, y = int(cols.min()), int(rows.min())
        height, width = int(rows.max()) + 1 - y, int(cols.max()) + 1 - x
        crop = rgba[y : y + height, x : x + width].copy()
        crop[..., 3][labels[y : y + height, x : x + width] != index] = 0
        parts.append((crop, x, y))
    return parts


def soften_alpha(rgba: np.ndarray, sigma: float) -> np.ndarray:
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    weighted = cv2.GaussianBlur(rgba[..., :3].astype(np.float32) * alpha[..., None], (0, 0), sigma)
    coverage = cv2.GaussianBlur(alpha, (0, 0), sigma)
    spread = weighted / np.maximum(coverage, 1e-6)[..., None]
    color = np.where(alpha[..., None] > 0, rgba[..., :3], np.clip(spread, 0, 255))
    soft = np.where(alpha > 0.999, 1.0, coverage)
    return np.dstack([color.astype(np.uint8), np.round(soft * 255).astype(np.uint8)])


def add_drop_shadow(
    rgba: np.ndarray, offset: tuple[int, int], sigma: float, opacity: float
) -> np.ndarray:
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    shift = np.float32([[1, 0, offset[0]], [0, 1, offset[1]]])
    moved = cv2.warpAffine(alpha, shift, alpha.shape[::-1], borderMode=cv2.BORDER_CONSTANT)
    shadow = cv2.GaussianBlur(moved, (0, 0), sigma) * opacity
    total = alpha + shadow * (1.0 - alpha)
    color = rgba[..., :3].astype(np.float32) * (alpha / np.maximum(total, 1e-6))[..., None]
    return np.dstack([np.round(color).astype(np.uint8), np.round(total * 255).astype(np.uint8)])
