import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from helpers import synthetic_face_points

from coverstamp.covers.prepare import (
    CoverFileError,
    PrepareError,
    find_cover_file,
    prepare_all,
    prepare_cover,
    silhouette_hex,
    sticker_candidates,
    trail_hex,
)
from coverstamp.covers.spec import CoverSpec, Region
from coverstamp.tracking.face import FaceLandmarks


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


class NoFaceTracker:
    def detect(self, frame: np.ndarray, ts_ms: int | None = None) -> FaceLandmarks | None:
        return None


class FixedFaceTracker:
    def detect(self, frame: np.ndarray, ts_ms: int | None = None) -> FaceLandmarks | None:
        return FaceLandmarks(np.tile(np.float32([10, 20]), (478, 1)))


FALLBACK = ((0.25, 0.5), (0.75, 0.5), (0.5, 0.8))


def face_spec(**extra: object) -> CoverSpec:
    return CoverSpec(
        id="cx",
        file="cx.png",
        look="paper_collage",
        plate="solid:#FFFFFF",
        needs_face=True,
        face_anchors=FALLBACK,
        **extra,
    )


def test_undetected_cover_face_falls_back_to_anchors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    image = np.zeros((100, 100, 3), np.uint8)

    prepared = prepare_cover(
        face_spec(), image, SinglePointSegmenter(), tmp_path / "none", tmp_path, NoFaceTracker()
    )

    expected = [[25, 50], [75, 50], [50, 80]]
    assert np.allclose(prepared.face_points, expected)
    saved = json.loads((tmp_path / "cx_face.json").read_text(encoding="utf-8"))
    assert np.allclose(saved["points"], expected)
    assert "anchor cadangan" in capsys.readouterr().out


def test_detected_cover_face_is_saved(tmp_path: Path) -> None:
    image = np.zeros((100, 100, 3), np.uint8)

    prepare_cover(
        face_spec(), image, SinglePointSegmenter(), tmp_path / "none", tmp_path, FixedFaceTracker()
    )

    saved = json.loads((tmp_path / "cx_face.json").read_text(encoding="utf-8"))
    assert np.array(saved["points"]).shape == (478, 2)


def test_cover_without_face_writes_no_face_file(tmp_path: Path) -> None:
    prepared_mask_width(tmp_path, {})

    assert not (tmp_path / "cx_face.json").exists()


def prepare_element(
    tmp_path: Path, name: str, box: tuple[float, float, float, float], image: np.ndarray
) -> tuple[np.ndarray, list[int]]:
    spec = face_spec(elements=(Region(name, box),))
    prepare_cover(
        spec, image, SinglePointSegmenter(), tmp_path / "overrides", tmp_path, NoFaceTracker()
    )
    rgba = cv2.imread(str(tmp_path / f"cx_{name}.png"), cv2.IMREAD_UNCHANGED)
    stats = json.loads((tmp_path / "cx.json").read_text(encoding="utf-8"))
    return rgba, stats["elements"][name]


def test_eye_strip_element_is_full_rectangle(tmp_path: Path) -> None:
    image = np.random.default_rng(5).integers(0, 255, (100, 100, 3), dtype=np.uint8)

    rgba, position = prepare_element(tmp_path, "eye_strip", (0.2, 0.2, 0.6, 0.4), image)

    assert rgba.shape == (20, 40, 4)
    assert rgba[..., 3].min() == 255
    assert np.array_equal(rgba[..., :3], image[20:40, 20:60])
    assert position == [20, 20]


def test_banana_element_keeps_only_yellow(tmp_path: Path) -> None:
    image = np.full((100, 100, 3), 250, np.uint8)
    image[25:35, 25:30] = (0, 220, 240)

    rgba, _ = prepare_element(tmp_path, "banana", (0.2, 0.2, 0.4, 0.4), image)

    assert rgba[5:15, 5:10, 3].min() == 255
    assert rgba[:4, :, 3].max() == 0
    assert rgba[:, 12:, 3].max() == 0


def test_heart_element_is_cut_out(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)
    image = np.clip(rng.normal(245, 4, (100, 100, 3)), 0, 255).astype(np.uint8)
    cv2.circle(image, (50, 50), 12, (40, 40, 220), -1)

    rgba, _ = prepare_element(tmp_path, "heart", (0.3, 0.3, 0.7, 0.7), image)

    assert rgba[20, 20, 3] == 255
    assert rgba[:3, :3, 3].max() == 0
    assert rgba[-3:, -3:, 3].max() == 0


def test_element_mask_override_is_used(tmp_path: Path) -> None:
    overrides = tmp_path / "overrides"
    overrides.mkdir()
    mask = np.zeros((100, 100), np.uint8)
    mask[22:26, 22:26] = 255
    cv2.imwrite(str(overrides / "cx_banana_mask.png"), mask)
    image = np.full((100, 100, 3), 250, np.uint8)

    rgba, _ = prepare_element(tmp_path, "banana", (0.2, 0.2, 0.4, 0.4), image)

    assert rgba[2:6, 2:6, 3].min() == 255
    assert int((rgba[..., 3] > 0).sum()) == 16


def skin_image(size: int = 200) -> np.ndarray:
    rng = np.random.default_rng(8)
    skin = np.array([120, 150, 210], np.float32)
    return np.clip(skin + rng.normal(0, 2, (size, size, 3)), 0, 255).astype(np.uint8)


PURPLE = (200, 40, 160)
EVERYWHERE = np.full((200, 200), 255, np.uint8)


def candidates_of(image: np.ndarray, area: np.ndarray = EVERYWHERE) -> np.ndarray:
    return sticker_candidates(image, area, EVERYWHERE, EVERYWHERE)


def test_sticker_candidates_find_colored_patch_inside_area() -> None:
    image = skin_image()
    image[60:80, 60:80] = PURPLE
    image[150:170, 150:170] = PURPLE
    area = np.zeros((200, 200), np.uint8)
    area[20:120, 20:120] = 255

    candidates = candidates_of(image, area)

    assert candidates[61:79, 61:79].min() == 255
    assert candidates[150:170, 150:170].max() == 0
    assert candidates[25:50, 90:115].max() == 0


def test_sticker_candidates_ignore_brighter_and_darker_skin() -> None:
    gain = np.linspace(0.6, 1.1, 200, dtype=np.float32)[None, :, None]
    image = np.clip(skin_image() * gain, 0, 255).astype(np.uint8)
    image[60:80, 60:80] = np.clip(skin_image(20) * 1.2, 0, 255).astype(np.uint8)
    image[120:140, 60:80] = np.clip(skin_image(20) * 0.5, 0, 255).astype(np.uint8)

    assert candidates_of(image).max() == 0


def test_sticker_candidates_drop_tiny_specks() -> None:
    image = skin_image()
    image[60:64, 60:64] = PURPLE

    assert candidates_of(image).max() == 0


def test_sticker_candidates_fill_small_holes_but_keep_skin_gaps() -> None:
    image = skin_image()
    image[40:80, 40:80] = PURPLE
    image[58:62, 58:62] = skin_image(4)
    image[100:160, 100:160] = PURPLE
    image[115:145, 115:145] = skin_image(30)

    candidates = candidates_of(image)

    assert candidates[58:62, 58:62].min() == 255
    assert candidates[120:140, 120:140].max() == 0
    assert candidates[102:112, 102:158].min() == 255


def test_sticker_candidates_drop_pieces_centered_outside_reach() -> None:
    image = skin_image()
    image[20:40, 20:40] = PURPLE
    image[100:120, 100:120] = PURPLE
    reach = np.zeros((200, 200), np.uint8)
    reach[80:140, 80:140] = 255

    candidates = sticker_candidates(image, EVERYWHERE, EVERYWHERE, reach)

    assert candidates[20:40, 20:40].max() == 0
    assert candidates[101:119, 101:119].min() == 255


class SyntheticFaceTracker:
    def detect(self, frame: np.ndarray, ts_ms: int | None = None) -> FaceLandmarks | None:
        return FaceLandmarks(synthetic_face_points((100.0, 100.0), 60.0))


def sticker_spec() -> CoverSpec:
    return CoverSpec(
        id="cs",
        file="cs.png",
        look="sticker_face",
        plate="solid:#8080FF",
        needs_face=True,
        face_anchors=FALLBACK,
        params={"include_tongue_letters": False, "face_expand": 1.4},
    )


def prepare_stickers(tmp_path: Path, override: np.ndarray | None) -> None:
    overrides = tmp_path / "overrides"
    overrides.mkdir()
    if override is not None:
        cv2.imwrite(str(overrides / "cs_stickers_mask.png"), override)
    prepare_cover(
        sticker_spec(),
        skin_image(),
        SinglePointSegmenter(),
        overrides,
        tmp_path,
        SyntheticFaceTracker(),
    )


def test_sticker_cover_writes_draft_and_preview(tmp_path: Path) -> None:
    prepare_stickers(tmp_path, None)

    draft = cv2.imread(str(tmp_path / "cs_stickers_draft.png"), cv2.IMREAD_GRAYSCALE)
    preview = cv2.imread(str(tmp_path / "cs_stickers_draft_preview.png"))
    assert draft.shape == (200, 200)
    assert set(np.unique(draft)) <= {0, 255}
    assert preview.shape == (200, 200, 3)
    assert not (tmp_path / "cs_stickers.png").exists()


def test_sticker_override_builds_rgba(tmp_path: Path) -> None:
    override = np.zeros((200, 200), np.uint8)
    override[90:110, 90:110] = 255

    prepare_stickers(tmp_path, override)

    rgba = cv2.imread(str(tmp_path / "cs_stickers.png"), cv2.IMREAD_UNCHANGED)
    assert rgba.shape == (200, 200, 4)
    assert np.array_equal(rgba[..., 3], override)
