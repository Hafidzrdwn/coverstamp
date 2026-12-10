from pathlib import Path

import cv2
import numpy as np
import pytest

from coverstamp.covers.prepare import (
    CoverFileError,
    PrepareError,
    find_cover_file,
    prepare_all,
    prepare_cover,
    silhouette_hex,
    trail_hex,
)
from coverstamp.covers.spec import CoverSpec, Region


def test_missing_cover_message(tmp_path: Path) -> None:
    covers = tmp_path / "covers"
    covers.mkdir()

    with pytest.raises(CoverFileError) as error:
        prepare_all(covers, tmp_path / "cache", tmp_path / "models")

    assert "c1.png" in str(error.value)
    assert "assets/covers" in str(error.value)


def test_find_cover_file_accepts_jpeg_extension(tmp_path: Path) -> None:
    (tmp_path / "c2.jpeg").write_bytes(b"x")

    assert find_cover_file(tmp_path, "c2.jpg") == tmp_path / "c2.jpeg"


def test_find_cover_file_prefers_exact_name(tmp_path: Path) -> None:
    (tmp_path / "c2.jpg").write_bytes(b"x")
    (tmp_path / "c2.jpeg").write_bytes(b"x")

    assert find_cover_file(tmp_path, "c2.jpg") == tmp_path / "c2.jpg"


def test_find_cover_file_missing_is_none(tmp_path: Path) -> None:
    assert find_cover_file(tmp_path, "c2.jpg") is None


def test_silhouette_hex_picks_darkest_subject_pixels() -> None:
    img = np.full((100, 100, 3), 200, np.uint8)
    img[:3] = (5, 10, 11)
    mask = np.ones((100, 100), np.float32)

    assert silhouette_hex(img, mask) == "#0B0A05"


def test_trail_hex_brightens_left_middle_of_plate() -> None:
    plate = np.zeros((90, 90, 3), np.uint8)
    plate[30:60, 0:30] = (50, 100, 200)

    assert trail_hex(plate) == "#F0783C"


class SinglePointSegmenter:
    def segment(self, frame: np.ndarray, ts_ms: int | None = None) -> np.ndarray:
        mask = np.zeros(frame.shape[:2], np.float32)
        mask[50, 50] = 1.0
        return mask


def prepared_mask_width(tmp_path: Path, params: dict) -> int:
    spec = CoverSpec(
        id="cx", file="cx.png", look="mini_tv_warm", plate="solid:#FFFFFF", params=params
    )
    image = np.zeros((100, 100, 3), np.uint8)

    prepared = prepare_cover(spec, image, SinglePointSegmenter(), tmp_path / "none", tmp_path)

    return int(prepared.fill_mask[50].sum())


def test_artist_mask_is_dilated_by_default_fraction(tmp_path: Path) -> None:
    assert prepared_mask_width(tmp_path, {}) == 7


def test_artist_mask_dilation_can_be_set_per_cover(tmp_path: Path) -> None:
    assert prepared_mask_width(tmp_path, {"artist_dilate_frac": 0.06}) == 13


def plate_from_override(tmp_path: Path, override_size: tuple[int, int]) -> np.ndarray:
    overrides = tmp_path / "overrides"
    overrides.mkdir()
    width, height = override_size
    cv2.imwrite(str(overrides / "cx_plate.png"), np.full((height, width, 3), 77, np.uint8))
    spec = CoverSpec(id="cx", file="cx.png", look="mini_tv_warm", plate="fill")
    image = np.zeros((100, 100, 3), np.uint8)

    return prepare_cover(spec, image, SinglePointSegmenter(), overrides, tmp_path).plate


def test_square_override_of_other_size_is_resized(tmp_path: Path) -> None:
    plate = plate_from_override(tmp_path, (64, 64))

    assert plate.shape == (100, 100, 3)
    assert int(plate[50, 50, 0]) == 77


def test_override_with_other_aspect_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(PrepareError, match="cx_plate.png"):
        plate_from_override(tmp_path, (100, 60))


def test_override_plate_still_erases_keep_regions(tmp_path: Path) -> None:
    overrides = tmp_path / "overrides"
    overrides.mkdir()
    override = np.full((100, 100, 3), 77, np.uint8)
    override[15:25, 15:25] = 255
    cv2.imwrite(str(overrides / "cx_plate.png"), override)
    spec = CoverSpec(
        id="cx", file="cx.png", look="mini_tv_warm", keep=(Region("pa", (0.1, 0.1, 0.3, 0.3)),)
    )

    prepared = prepare_cover(
        spec, np.zeros((100, 100, 3), np.uint8), SinglePointSegmenter(), overrides, tmp_path
    )

    assert abs(int(prepared.plate[20, 20, 0]) - 77) <= 4
