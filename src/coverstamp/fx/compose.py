import cv2
import numpy as np

from coverstamp.geometry import Rect


def alpha_over(dst: np.ndarray, src: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    blended = dst.astype(np.float32) + (src.astype(np.float32) - dst) * a
    return np.clip(blended + 0.5, 0, 255).astype(np.uint8)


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
    return np.clip(cv2.GaussianBlur(mask, (0, 0), sigma), 0.0, 1.0)
