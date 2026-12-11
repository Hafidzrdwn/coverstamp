import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from coverstamp.covers.spec import CoverSpec
from coverstamp.fx.compose import add_drop_shadow, soften_alpha, split_alpha_parts
from coverstamp.fx.warp import barycentric_anchor, delaunay_triangles, pull_inside
from coverstamp.tracking.face import FACE_OVAL, warp_points

PREPARE_COMMAND = "uv run coverstamp prepare"
CACHE_DIR = Path("assets") / "cache"
STICKER_MIN_AREA = 20
STICKER_PAD = 5
STICKER_EDGE_SIGMA = 0.7
STICKER_SHADOW_OFFSET = (1, 2)
STICKER_SHADOW_SIGMA = 1.5
STICKER_SHADOW_OPACITY = 0.35


class AssetsMissingError(Exception):
    pass


@dataclass
class StickerPart:
    rgba: np.ndarray
    origin: np.ndarray
    center: np.ndarray
    triangle: np.ndarray
    weights: np.ndarray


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
    sticker_parts: list[StickerPart] | None = None


def load_assets(cache_dir: Path, specs: Mapping[str, CoverSpec]) -> dict[str, CoverAssets]:
    return {cover_id: _load_cover(cache_dir, spec) for cover_id, spec in specs.items()}


def _load_cover(cache_dir: Path, spec: CoverSpec) -> CoverAssets:
    plate = _read_image(cache_dir / f"{spec.id}_plate.png", spec)
    overlays = {
        region.name: _read_image(cache_dir / f"{spec.id}_{region.name}.png", spec)
        for region in spec.keep
    }
    elements = {
        region.name: _read_image(cache_dir / f"{spec.id}_{region.name}.png", spec)
        for region in spec.elements
    }
    face_points = None
    if spec.needs_face:
        face = _read_json(cache_dir / f"{spec.id}_face.json", spec)
        face_points = np.array(face["points"], np.float32)
    stickers, parts = _read_stickers(cache_dir, spec, face_points)
    return CoverAssets(
        spec=spec,
        size=(plate.shape[1], plate.shape[0]),
        plate=plate,
        overlays=overlays,
        elements=elements,
        stats=_read_json(cache_dir / f"{spec.id}.json", spec),
        face_points=face_points,
        stickers=stickers,
        sticker_parts=parts,
    )


def build_sticker_parts(
    stickers: np.ndarray, face_points: np.ndarray, max_radius: float
) -> list[StickerPart]:
    points = warp_points(face_points)
    triangles = delaunay_triangles(points)
    oval = face_points[list(FACE_OVAL)].astype(np.float32)
    contour = cv2.convexHull(oval).reshape(-1, 2)
    face_center = oval.mean(axis=0)
    parts = []
    for crop, x, y in split_alpha_parts(stickers, STICKER_MIN_AREA):
        rows, cols = np.nonzero(crop[..., 3])
        pixels = np.stack([x + cols, y + rows], axis=1).astype(np.float32)
        center = pixels.mean(axis=0)
        anchor = _keep_on_face(center, pixels, contour, face_center, max_radius)
        triangle, weights = barycentric_anchor(anchor, points, triangles)
        origin = np.array([x - STICKER_PAD, y - STICKER_PAD], np.float32)
        parts.append(StickerPart(_finish_sticker(crop), origin, center, triangle, weights))
    return parts


def _keep_on_face(
    center: np.ndarray,
    pixels: np.ndarray,
    contour: np.ndarray,
    face_center: np.ndarray,
    max_radius: float,
) -> np.ndarray:
    # The cover face is turned and its forehead is taller, so stickers near or past its
    # contour would land on hair or background; their outer edge is kept inside instead.
    outward = center - face_center
    length = float(np.hypot(*outward))
    if length < 1e-6:
        return center
    unit = outward / length
    far_edge = center + unit * float(((pixels - center) @ unit).max())
    return center + pull_inside(far_edge, contour, face_center, max_radius) - far_edge


def _finish_sticker(crop: np.ndarray) -> np.ndarray:
    padded = cv2.copyMakeBorder(crop, *[STICKER_PAD] * 4, cv2.BORDER_CONSTANT, value=0)
    soft = soften_alpha(padded, STICKER_EDGE_SIGMA)
    return add_drop_shadow(
        soft, STICKER_SHADOW_OFFSET, STICKER_SHADOW_SIGMA, STICKER_SHADOW_OPACITY
    )


def _read_stickers(
    cache_dir: Path, spec: CoverSpec, face_points: np.ndarray | None
) -> tuple[np.ndarray | None, list[StickerPart] | None]:
    stickers_path = cache_dir / f"{spec.id}_stickers.png"
    if not stickers_path.is_file():
        return None, None
    stickers = _read_image(stickers_path, spec)
    if face_points is None or len(face_points) == 3:
        return stickers, None
    return stickers, build_sticker_parts(stickers, face_points, spec.params["sticker_max_radius"])


def _read_json(path: Path, spec: CoverSpec) -> dict[str, Any]:
    if not path.is_file():
        raise _missing(spec, path)
    return json.loads(path.read_text(encoding="utf-8"))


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
