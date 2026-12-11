from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

Triple = tuple[float, float, float]
# Keeps a nearly flat source (one LAB unit of spread) from being stretched into noise.
MIN_SOURCE_STD = 1.0
# 8-bit LAB in OpenCV stores L·255/100 and a, b shifted by 128.
LAB8_SCALE = np.array([255.0 / 100.0, 1.0, 1.0])
LAB8_OFFSET = np.array([0.0, 128.0, 128.0])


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


def color_transfer(
    img: np.ndarray, target: LabStats, strength: float, mask: np.ndarray | None = None
) -> np.ndarray:
    if strength <= 0:
        return img.copy()
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    inside = None if mask is None else (mask > 0.5).astype(np.uint8)
    if inside is not None and not inside.any():
        inside = None
    source_mean, source_std = (v.ravel() for v in cv2.meanStdDev(lab, mask=inside))
    target_mean = np.array(target.mean) * LAB8_SCALE + LAB8_OFFSET
    target_std = np.array(target.std) * LAB8_SCALE
    ratio = target_std / np.maximum(source_std, MIN_SOURCE_STD * LAB8_SCALE)
    gain = 1.0 - strength + strength * ratio
    offset = strength * (target_mean - ratio * source_mean)
    affine = np.hstack([np.diag(gain), offset[:, None]]).astype(np.float32)
    return cv2.cvtColor(cv2.transform(lab, affine), cv2.COLOR_LAB2BGR)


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


def contrast(img: np.ndarray, gain: float, mask: np.ndarray | None = None) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    inside = None if mask is None else (mask > 0.5).astype(np.uint8)
    if inside is not None and not inside.any():
        inside = None
    pivot = cv2.mean(lab[..., 0], mask=inside)[0]
    lab[..., 0] = cv2.convertScaleAbs(lab[..., 0], alpha=gain, beta=pivot * (1.0 - gain))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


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
