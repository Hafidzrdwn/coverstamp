import cv2
import numpy as np

HIGH_PASS_SIGMA = 3.0


def add_grain(
    img: np.ndarray, sigma: float, rng: np.random.Generator, mask: np.ndarray | None = None
) -> np.ndarray:
    if sigma <= 0:
        return img.copy()
    noise = rng.normal(0.0, sigma, img.shape[:2]).astype(np.float32)
    if mask is not None:
        noise *= mask
    return np.clip(img.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)


def estimate_grain(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    high_pass = gray - cv2.GaussianBlur(gray, (0, 0), HIGH_PASS_SIGMA)
    if mask is not None:
        high_pass = high_pass[mask > 0.5]
    return float(high_pass.std()) if high_pass.size else 0.0


def motion_blur(img: np.ndarray, length_px: int) -> np.ndarray:
    if length_px <= 1:
        return img.copy()
    kernel = np.full((1, length_px), 1.0 / length_px, np.float32)
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)
