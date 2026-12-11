import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from coverstamp.covers.spec import CoverSpec
from coverstamp.fx.compose import add_drop_shadow, soften_alpha, split_touching_parts
from coverstamp.fx.layout import spread_stickers
from coverstamp.fx.warp import barycentric_anchor, delaunay_triangles
from coverstamp.tracking.face import (
    EYE_POINTS,
    FACE_OVAL,
    OUTER_LIP_POINTS,
    frontal_points,
    warp_points,
)

PREPARE_COMMAND = "uv run coverstamp prepare"
CACHE_DIR = Path("assets") / "cache"
STICKER_MIN_AREA = 20
# Sizes below are shares of the cover face width. Stickers that touch on the cover are told
# apart by eroding about 3 px of the 1200 px cover; dots narrower than 2% read as dirt.
STICKER_SPLIT_FRAC = 0.014
STICKER_MIN_RADIUS = 0.02
STICKER_EYE_MARGIN = 0.05
STICKER_LIP_MARGIN = 0.07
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
    stickers: np.ndarray, face_points: np.ndarray, max_radius: float, scale: float, gap: float
) -> list[StickerPart]:
    # The cover face is turned; laying the stickers out on a frontal copy of it spreads them
    # evenly over a camera face instead of crowding the side that faces away on the cover.
    frontal = frontal_points(face_points)
    face_width = float(np.ptp(frontal[list(FACE_OVAL), 0]))
    erode_px = max(1, round(STICKER_SPLIT_FRAC * face_width))
    pieces = [
        piece
        for piece in split_touching_parts(stickers, erode_px, STICKER_MIN_AREA)
        if _equal_radius(piece[0]) >= STICKER_MIN_RADIUS * face_width
    ]
    if not pieces:
        return []
    cover_points, layout_points = warp_points(face_points), warp_points(frontal)
    cover_triangles, layout_triangles = (
        delaunay_triangles(cover_points),
        delaunay_triangles(layout_points),
    )
    centers, starts, radii, reach = [], [], [], []
    for crop, x, y in pieces:
        rows, cols = np.nonzero(crop[..., 3])
        pixels = np.stack([x + cols, y + rows], axis=1).astype(np.float32)
        center = pixels.mean(axis=0)
        triangle, weights = barycentric_anchor(center, cover_points, cover_triangles)
        centers.append(center)
        starts.append(weights @ layout_points[triangle])
        radii.append(scale * _equal_radius(crop))
        reach.append(scale * float(np.linalg.norm(pixels - center, axis=1).max()))
    room, corner = _sticker_room(frontal, face_width, max_radius)
    anchors = corner + spread_stickers(
        np.array(starts) - corner, np.array(radii), np.array(reach), room, gap * face_width
    )
    parts = []
    for (crop, x, y), center, anchor in zip(pieces, centers, anchors, strict=True):
        triangle, weights = barycentric_anchor(anchor, layout_points, layout_triangles)
        origin = np.array([x - STICKER_PAD, y - STICKER_PAD], np.float32)
        parts.append(StickerPart(_finish_sticker(crop), origin, center, triangle, weights))
    return parts


def _equal_radius(crop: np.ndarray) -> float:
    return float(np.sqrt(np.count_nonzero(crop[..., 3]) / np.pi))


def _sticker_room(
    face: np.ndarray, face_width: float, max_radius: float
) -> tuple[np.ndarray, np.ndarray]:
    oval = face[list(FACE_OVAL)]
    center = oval.mean(axis=0)
    outline = center + max_radius * (oval - center)
    corner = np.floor(outline.min(axis=0)) - 2.0
    width, height = (np.ceil(outline.max(axis=0) - corner) + 3.0).astype(int)
    room = np.zeros((height, width), np.uint8)
    _fill_hull(room, outline - corner)
    for group, margin in (
        (EYE_POINTS[:4], STICKER_EYE_MARGIN),
        (EYE_POINTS[4:], STICKER_EYE_MARGIN),
        (OUTER_LIP_POINTS, STICKER_LIP_MARGIN),
    ):
        blocked = np.zeros_like(room)
        _fill_hull(blocked, face[list(group)] - corner)
        radius = max(1, round(margin * face_width))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        room[cv2.dilate(blocked, kernel) > 0] = 0
    return room, corner


def _fill_hull(image: np.ndarray, points: np.ndarray) -> None:
    hull = cv2.convexHull(np.round(points).astype(np.int32))
    cv2.fillConvexPoly(image, hull, 1)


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
    params = spec.params
    parts = build_sticker_parts(
        stickers,
        face_points,
        params["sticker_max_radius"],
        params["sticker_scale"],
        params["sticker_gap"],
    )
    return stickers, parts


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
