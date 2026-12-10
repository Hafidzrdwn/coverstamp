import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from coverstamp.covers.spec import CoverSpec

PREPARE_COMMAND = "uv run coverstamp prepare"
CACHE_DIR = Path("assets") / "cache"


class AssetsMissingError(Exception):
    pass


@dataclass
class CoverAssets:
    spec: CoverSpec
    size: tuple[int, int]
    plate: np.ndarray
    overlays: dict[str, np.ndarray]
    elements: dict[str, np.ndarray] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    face_points: np.ndarray | None = None
    stickers: np.ndarray | None = None
    sticker_triangles: np.ndarray | None = None


def load_assets(cache_dir: Path, specs: Mapping[str, CoverSpec]) -> dict[str, CoverAssets]:
    return {cover_id: _load_cover(cache_dir, spec) for cover_id, spec in specs.items()}


def _load_cover(cache_dir: Path, spec: CoverSpec) -> CoverAssets:
    plate = _read_image(cache_dir / f"{spec.id}_plate.png", spec)
    overlays = {
        region.name: _read_image(cache_dir / f"{spec.id}_{region.name}.png", spec)
        for region in spec.keep
    }
    stats_path = cache_dir / f"{spec.id}.json"
    if not stats_path.is_file():
        raise _missing(spec, stats_path)
    return CoverAssets(
        spec=spec,
        size=(plate.shape[1], plate.shape[0]),
        plate=plate,
        overlays=overlays,
        stats=json.loads(stats_path.read_text(encoding="utf-8")),
    )


def _read_image(path: Path, spec: CoverSpec) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None
    if image is None:
        raise _missing(spec, path)
    return image


def _missing(spec: CoverSpec, path: Path) -> AssetsMissingError:
    return AssetsMissingError(
        f"Aset cover {spec.id} belum ada ('{path}' tidak ditemukan). "
        f"Jalankan `{PREPARE_COMMAND}` dulu."
    )
