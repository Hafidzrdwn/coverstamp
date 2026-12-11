import cv2
import numpy as np

HIGH_PASS_SIGMA = 3.0


class GrainTexture:
    """Unit noise made once and read at a random offset, so per-frame grain costs no RNG."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._noise = np.empty((0, 0), np.float32)
        self._grain = np.empty((0, 0, 3), np.int16)
        self._grain_sigma = 0.0

    def sample(self, shape: tuple[int, int]) -> np.ndarray:
        self._grow(shape)
        return self._window(self._noise, shape)

    def sample_grain(self, shape: tuple[int, int], sigma: float) -> np.ndarray:
        self._grow(shape)
        if self._grain_sigma != sigma or self._grain.shape[:2] != self._noise.shape:
            mono = np.rint(self._noise * np.float32(sigma)).astype(np.int16)
            self._grain, self._grain_sigma = cv2.merge([mono, mono, mono]), sigma
        return self._window(self._grain, shape)

    def _grow(self, shape: tuple[int, int]) -> None:
        height, width = shape
        if self._noise.shape[0] < 2 * height or self._noise.shape[1] < 2 * width:
            self._noise = self._rng.standard_normal((2 * height, 2 * width), dtype=np.float32)

    def _window(self, source: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        height, width = shape
        y = int(self._rng.integers(0, source.shape[0] - height + 1))
        x = int(self._rng.integers(0, source.shape[1] - width + 1))
        return source[y : y + height, x : x + width]


def add_grain(
    img: np.ndarray, sigma: float, texture: GrainTexture, mask: np.ndarray | None = None
) -> np.ndarray:
    if sigma <= 0:
        return img.copy()
    if mask is None:
        return cv2.add(img, texture.sample_grain(img.shape[:2], sigma), dtype=cv2.CV_8U)
    noise = texture.sample(img.shape[:2]) * sigma * mask
    noise16 = np.rint(noise).astype(np.int16)
    return cv2.add(img, cv2.merge([noise16, noise16, noise16]), dtype=cv2.CV_8U)


def add_color_noise(
    img: np.ndarray, sigma: float, texture: GrainTexture, mask: np.ndarray | None = None
) -> np.ndarray:
    height, width = img.shape[:2]
    noise = (texture.sample((height, 3 * width)) * np.float32(sigma)).reshape(height, width, 3)
    if mask is not None:
        noise *= mask[..., None]
    return cv2.add(img, np.rint(noise).astype(np.int16), dtype=cv2.CV_8U)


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
