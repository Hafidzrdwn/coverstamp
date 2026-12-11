from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

Triple = tuple[float, float, float]
# Keeps a nearly flat source (one LAB unit of spread) from being stretched into noise.
MIN_SOURCE_STD = 1.0


@dataclass(frozen=True)
class LabStats:
    mean: Triple
    std: Triple

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": list(self.mean), "std": list(self.std)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LabStats":
        return cls(mean=_triple(data["mean"]), std=_triple(data["std"]))


def hex_to_bgr(color_hex: str) -> tuple[int, int, int]:
    digits = color_hex.removeprefix("#")
    red, green, blue = (int(digits[i : i + 2], 16) for i in (0, 2, 4))
    return blue, green, red


def bgr_to_hex(color_bgr: tuple[int, int, int]) -> str:
    blue, green, red = (int(round(c)) for c in color_bgr)
    return f"#{red:02X}{green:02X}{blue:02X}"


def to_lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def lab_stats(img: np.ndarray, mask: np.ndarray | None = None) -> LabStats:
    lab = to_lab(img).reshape(-1, 3)
    if mask is not None:
        lab = lab[mask.reshape(-1) > 0.5]
    if lab.size == 0:
        raise ValueError("lab_stats needs at least one pixel inside the mask")
    return LabStats(mean=_triple(lab.mean(axis=0)), std=_triple(lab.std(axis=0)))


def from_lab(lab: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR)
    return np.clip(bgr * 255.0 + 0.5, 0, 255).astype(np.uint8)


def color_transfer(
    img: np.ndarray, target: LabStats, strength: float, mask: np.ndarray | None = None
) -> np.ndarray:
    if strength <= 0:
        return img.copy()
    lab = to_lab(img)
    pixels = lab.reshape(-1, 3)
    if mask is not None and (mask > 0.5).any():
        pixels = pixels[mask.reshape(-1) > 0.5]
    source_mean = pixels.mean(axis=0)
    source_std = np.maximum(pixels.std(axis=0), MIN_SOURCE_STD)
    target_mean = np.array(target.mean, np.float32)
    target_std = np.array(target.std, np.float32)
    moved = (lab - source_mean) * (target_std / source_std) + target_mean
    return from_lab(lab + (moved - lab) * strength)


def stretch_levels(
    img: np.ndarray, mask: np.ndarray, low_pct: float, high_pct: float
) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inside = (mask > 0.5).astype(np.uint8)
    histogram = cv2.calcHist([gray], [0], inside, [256], [0, 256]).ravel()
    total = histogram.sum()
    if total == 0:
        return gray
    cumulative = np.cumsum(histogram)
    low, high = np.searchsorted(cumulative, (low_pct / 100 * total, high_pct / 100 * total))
    levels = np.arange(256, dtype=np.float32)
    lut = np.clip((levels - low) * (255.0 / max(float(high - low), 1.0)) + 0.5, 0, 255)
    return cv2.LUT(gray, lut.astype(np.uint8))


def duotone(img: np.ndarray, dark_hex: str, light_hex: str, gamma: float = 1.0) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    level = np.power(np.arange(256, dtype=np.float32) / 255.0, gamma)[:, None]
    dark = np.array(hex_to_bgr(dark_hex), np.float32)
    light = np.array(hex_to_bgr(light_hex), np.float32)
    lut = np.clip(dark + (light - dark) * level + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(cv2.merge([gray, gray, gray]), lut[:, None, :])


def _triple(values: Any) -> Triple:
    a, b, c = (float(v) for v in values)
    return a, b, c
