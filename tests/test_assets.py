import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from helpers import synthetic_face_points

from coverstamp.covers.assets import STICKER_PAD, AssetsMissingError, load_assets
from coverstamp.covers.spec import COVERS
from coverstamp.tracking.face import warp_points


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


FACE = synthetic_face_points((600.0, 600.0), 300.0)


def write_stickers(cache: Path, face_points: np.ndarray) -> None:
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
    assert np.allclose(first.weights @ warp_points(FACE)[first.triangle], first.center, atol=0.01)


def test_stickers_without_cover_face_have_no_parts(tmp_path: Path) -> None:
    write_fake_cache(tmp_path, "c3", (1200, 1200))
    write_stickers(tmp_path, np.array([[500, 450], [600, 460], [560, 650]], np.float32))

    assets = load_assets(tmp_path, {"c3": COVERS["c3"]})["c3"]

    assert assets.stickers is not None
    assert assets.sticker_parts is None


def anchored_part(tmp_path: Path, rows: slice, cols: slice) -> tuple[np.ndarray, np.ndarray]:
    write_fake_cache(tmp_path, "c3", (1200, 1200))
    stickers = np.zeros((1200, 1200, 4), np.uint8)
    stickers[rows, cols] = 255
    cv2.imwrite(str(tmp_path / "c3_stickers.png"), stickers)
    (tmp_path / "c3_face.json").write_text(json.dumps({"points": FACE.tolist()}), encoding="utf-8")

    parts = load_assets(tmp_path, {"c3": COVERS["c3"]})["c3"].sticker_parts

    assert parts is not None and len(parts) == 1
    return parts[0].center, parts[0].weights @ warp_points(FACE)[parts[0].triangle]


ALLOWED_RADIUS = COVERS["c3"].params["sticker_max_radius"] * 300


def test_sticker_beyond_the_face_contour_is_moved_onto_the_face(tmp_path: Path) -> None:
    center, anchor = anchored_part(tmp_path, slice(200, 240), slice(580, 620))

    top_edge = anchor[1] - (center[1] - 200)
    assert np.allclose(center, (599.5, 219.5))
    assert anchor[0] == pytest.approx(599.5, abs=1)
    assert 600 - top_edge == pytest.approx(ALLOWED_RADIUS, abs=2)


def test_tall_sticker_is_moved_until_its_far_edge_is_on_the_face(tmp_path: Path) -> None:
    center, anchor = anchored_part(tmp_path, slice(280, 380), slice(590, 610))

    assert 600 - center[1] < ALLOWED_RADIUS
    top_edge = anchor[1] - (center[1] - 280)
    assert 600 - top_edge == pytest.approx(ALLOWED_RADIUS, abs=2)


def test_sticker_well_inside_the_face_keeps_its_place(tmp_path: Path) -> None:
    center, anchor = anchored_part(tmp_path, slice(560, 600), slice(620, 680))

    assert np.allclose(anchor, center, atol=0.01)
