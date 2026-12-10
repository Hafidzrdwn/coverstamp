from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

Triple = tuple[float, float, float]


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


def _triple(values: Any) -> Triple:
    a, b, c = (float(v) for v in values)
    return a, b, c
