import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from helpers import frontal_face_points

from coverstamp.covers.assets import STICKER_PAD, AssetsMissingError, load_assets
from coverstamp.covers.spec import COVERS
from coverstamp.tracking.face import (
    EYE_POINTS,
    FACE_OVAL,
    OUTER_LIP_POINTS,
    warp_points,
)


def write_fake_cache(cache: Path, cover_id: str, size: tuple[int, int]) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cache / f"{cover_id}_plate.png"), np.full((size[1], size[0], 3), 90, np.uint8))
    for region in COVERS[cover_id].keep:
        cv2.imwrite(str(cache / f"{cover_id}_{region.name}.png"), np.zeros((5, 8, 3), np.uint8))
    stats: dict = {"subject": {"mean": [50, 0, 0], "std": [10, 2, 2]}, "grain": 3.0}
    spec = COVERS[cover_id]
    if spec.elements:
        stats["elements"] = {region.name: [4, 6] for region in spec.elements}
        for region in spec.elements:
            rgba = np.full((7, 9, 4), 200, np.uint8)
            cv2.imwrite(str(cache / f"{cover_id}_{region.name}.png"), rgba)
    if spec.needs_face:
        points = {"points": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}
        (cache / f"{cover_id}_face.json").write_text(json.dumps(points), encoding="utf-8")
    (cache / f"{cover_id}.json").write_text(json.dumps(stats), encoding="utf-8")


def test_load_assets_reads_cache(tmp_path: Path) -> None:
    write_fake_cache(tmp_path, "c6", (736, 736))

    assets = load_assets(tmp_path, {"c6": COVERS["c6"]})["c6"]

    assert assets.size == (736, 736)
    assert assets.plate.shape == (736, 736, 3)
    assert set(assets.overlays) == {"title", "pa"}
    assert assets.stats["grain"] == 3.0
    assert assets.elements == {}
    assert assets.face_points is None
    assert assets.stickers is None


def test_missing_cache_message(tmp_path: Path) -> None:
    with pytest.raises(AssetsMissingError, match="uv run coverstamp prepare"):
        load_assets(tmp_path, {"c1": COVERS["c1"]})


def test_load_assets_reads_face_points_and_elements(tmp_path: Path) -> None:
    write_fake_cache(tmp_path, "c4", (1900, 1900))

    assets = load_assets(tmp_path, {"c4": COVERS["c4"]})["c4"]

    assert assets.face_points is not None
    assert assets.face_points.shape == (3, 2)
    assert set(assets.elements) == {"eye_strip", "banana", "heart"}
    assert assets.elements["heart"].shape == (7, 9, 4)


def test_missing_face_file_asks_for_prepare(tmp_path: Path) -> None:
    write_fake_cache(tmp_path, "c4", (1900, 1900))
    (tmp_path / "c4_face.json").unlink()

    with pytest.raises(AssetsMissingError, match="c4_face.json"):
        load_assets(tmp_path, {"c4": COVERS["c4"]})


def test_stickers_are_optional(tmp_path: Path) -> None:
    write_fake_cache(tmp_path, "c3", (1200, 1200))

    assets = load_assets(tmp_path, {"c3": COVERS["c3"]})["c3"]

    assert assets.stickers is None
    assert assets.sticker_parts is None


FACE = frontal_face_points((600.0, 560.0), 300.0)
FACE_WIDTH = 600.0
PARAMS = COVERS["c3"].params


def write_stickers(
    cache: Path, face_points: np.ndarray, stickers: np.ndarray | None = None
) -> None:
    if stickers is None:
        stickers = np.zeros((1200, 1200, 4), np.uint8)
        stickers[500:540, 500:560] = 255
        stickers[700:720, 600:640] = 255
    cv2.imwrite(str(cache / "c3_stickers.png"), stickers)
    face = {"points": face_points.tolist()}
    (cache / "c3_face.json").write_text(json.dumps(face), encoding="utf-8")


def test_load_assets_splits_stickers_into_anchored_parts(tmp_path: Path) -> None:
    write_fake_cache(tmp_path, "c3", (1200, 1200))
    write_stickers(tmp_path, FACE)

    assets = load_assets(tmp_path, {"c3": COVERS["c3"]})["c3"]

    assert assets.stickers is not None
    assert assets.sticker_parts is not None
    assert len(assets.sticker_parts) == 2
    first = assets.sticker_parts[0]
    assert first.rgba.shape == (40 + 2 * STICKER_PAD, 60 + 2 * STICKER_PAD, 4)
    assert np.allclose(first.origin, (500 - STICKER_PAD, 500 - STICKER_PAD))
    assert np.allclose(first.center, (529.5, 519.5))
    assert 0 < first.rgba[STICKER_PAD - 1, STICKER_PAD + 30, 3] < 255
    assert first.weights.sum() == pytest.approx(1.0)


def test_stickers_without_cover_face_have_no_parts(tmp_path: Path) -> None:
    write_fake_cache(tmp_path, "c3", (1200, 1200))
    write_stickers(tmp_path, np.array([[500, 450], [600, 460], [560, 650]], np.float32))

    assets = load_assets(tmp_path, {"c3": COVERS["c3"]})["c3"]

    assert assets.stickers is not None
    assert assets.sticker_parts is None


Box = tuple[int, int, int, int]


def laid_out(tmp_path: Path, boxes: list[Box]) -> np.ndarray:
    stickers = np.zeros((1200, 1200, 4), np.uint8)
    for top, left, height, width in boxes:
        stickers[top : top + height, left : left + width] = 255
    write_fake_cache(tmp_path, "c3", (1200, 1200))
    write_stickers(tmp_path, FACE, stickers)

    parts = load_assets(tmp_path, {"c3": COVERS["c3"]})["c3"].sticker_parts

    assert parts is not None and len(parts) == len(boxes)
    by_box = sorted(parts, key=lambda part: (part.center[1], part.center[0]))
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i][0], boxes[i][1]))
    placed = np.zeros((len(boxes), 2), np.float32)
    for index, part in zip(order, by_box, strict=True):
        placed[index] = part.weights @ warp_points(FACE)[part.triangle]
    return placed


def reach(box: Box) -> float:
    return PARAMS["sticker_scale"] * float(np.hypot(box[2] / 2, box[3] / 2))


def hull(indices: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
    points = FACE[list(indices)]
    center = points.mean(axis=0)
    return cv2.convexHull((center + scale * (points - center)).astype(np.float32))


def edge_distance(polygon: np.ndarray, point: np.ndarray) -> float:
    return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), True)


def test_stickers_stay_on_the_face_and_off_the_eyes_and_mouth(tmp_path: Path) -> None:
    boxes = [
        (150, 590, 30, 30),
        (300, 560, 30, 40),
        (490, 440, 30, 30),
        (600, 420, 30, 30),
        (720, 580, 30, 40),
    ]

    placed = laid_out(tmp_path, boxes)

    face = hull(FACE_OVAL, PARAMS["sticker_max_radius"])
    keep_out = [hull(EYE_POINTS[:4]), hull(EYE_POINTS[4:]), hull(OUTER_LIP_POINTS)]
    for box, point in zip(boxes, placed, strict=True):
        assert edge_distance(face, point) >= reach(box) - 2.0
        for area in keep_out:
            assert -edge_distance(area, point) >= reach(box)


def test_stickers_keep_a_gap_between_them(tmp_path: Path) -> None:
    boxes = [(560 + 36 * i, 420 + 10 * (i % 2), 30, 30) for i in range(6)]

    placed = laid_out(tmp_path, boxes)

    radius = PARAMS["sticker_scale"] * np.sqrt(30 * 30 / np.pi)
    distance = np.linalg.norm(placed[:, None] - placed[None], axis=2)
    needed = 2 * radius + PARAMS["sticker_gap"] * FACE_WIDTH
    assert distance[~np.eye(len(boxes), dtype=bool)].min() >= needed - 1.0


def test_clumped_stickers_spread_across_the_whole_face(tmp_path: Path) -> None:
    boxes = [(560 + 40 * (i // 3), 380 + 40 * (i % 3), 30, 30) for i in range(9)]

    placed = laid_out(tmp_path, boxes)

    assert (placed[:, 0] < 540).any() and (placed[:, 0] > 660).any()
    assert np.ptp(placed[:, 1]) > 250


def test_specks_are_not_stickers(tmp_path: Path) -> None:
    stickers = np.zeros((1200, 1200, 4), np.uint8)
    stickers[600:640, 400:440] = 255
    stickers[300:306, 600:606] = 255
    write_fake_cache(tmp_path, "c3", (1200, 1200))
    write_stickers(tmp_path, FACE, stickers)

    parts = load_assets(tmp_path, {"c3": COVERS["c3"]})["c3"].sticker_parts

    assert parts is not None and len(parts) == 1


def test_touching_stickers_become_separate_parts(tmp_path: Path) -> None:
    stickers = np.zeros((1200, 1200, 4), np.uint8)
    cv2.circle(stickers, (420, 620), 40, (0, 0, 255, 255), -1)
    cv2.circle(stickers, (490, 620), 30, (255, 0, 0, 255), -1)
    write_fake_cache(tmp_path, "c3", (1200, 1200))
    write_stickers(tmp_path, FACE, stickers)

    parts = load_assets(tmp_path, {"c3": COVERS["c3"]})["c3"].sticker_parts

    assert parts is not None and len(parts) == 2
