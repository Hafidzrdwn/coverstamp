import cv2
import numpy as np


def normalized_fill(
    img: np.ndarray, keep: np.ndarray, sigmas: tuple[float, ...] = (8, 32, 96, 256)
) -> np.ndarray:
    source = img.astype(np.float32)
    keep = keep.astype(np.float32)
    out, filled = source.copy(), keep.copy()
    weighted = source * keep[..., None]
    for sigma in sigmas:
        num = _blur(weighted, sigma)
        den = _blur(keep, sigma)[..., None]
        need = (filled < 0.5) & (den[..., 0] > 0.02)
        out[need] = (num / np.maximum(den, 1e-4))[need]
        filled[need] = 1
    return out


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)
