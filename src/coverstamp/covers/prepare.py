import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from coverstamp.covers.spec import COVERS, CoverSpec, Region
from coverstamp.fx.color import bgr_to_hex, hex_to_bgr, lab_stats
from coverstamp.fx.fill import normalized_fill
from coverstamp.fx.texture import GrainTexture, add_grain, estimate_grain
from coverstamp.geometry import Rect, pad_box
from coverstamp.tracking.models import require_model
from coverstamp.tracking.segmenter import PersonSegmenter

# The landscape model beats multiclass on these covers: multiclass misreads the c7 night sky
# as a person and leaves holes in the blurred c2 silhouette.
SEGMENT_MODEL = "selfie_segmenter_landscape.tflite"
ARTIST_THRESHOLD = 0.3
ARTIST_DILATE_FRAC = 0.03
PLATE_BLUR_SIGMA = 6.0
# AI-edited overrides come back at the model's own resolution, usually still the cover's shape.
OVERRIDE_ASPECT_TOLERANCE = 0.02
PLATE_SEAM_SIGMA = 2.0
SILHOUETTE_PERCENTILE = 2.0
TRAIL_BRIGHTEN = 1.2
JPEG_EXTENSIONS = (".jpg", ".jpeg")
PREVIEW_TILE = 240
PREVIEW_HEADER = 32
PREVIEW_LABEL = 48
PREVIEW_COLUMNS = ("asli", "mask artis + region", "plate", "overlay")


class CoverFileError(Exception):
    pass


class PrepareError(Exception):
    pass


@dataclass
class PreparedCover:
    spec: CoverSpec
    image: np.ndarray
    fill_mask: np.ndarray
    plate: np.ndarray
    overlays: dict[str, np.ndarray]


def find_cover_file(covers_dir: Path, file_name: str) -> Path | None:
    exact = covers_dir / file_name
    if exact.is_file():
        return exact
    if exact.suffix.lower() in JPEG_EXTENSIONS:
        for extension in JPEG_EXTENSIONS:
            candidate = exact.with_suffix(extension)
            if candidate.is_file():
                return candidate
    return None


def prepare_all(covers_dir: Path, cache_dir: Path, models_dir: Path) -> None:
    sources = _locate_covers(covers_dir)
    model_path = require_model(models_dir, SEGMENT_MODEL)
    cache_dir.mkdir(parents=True, exist_ok=True)
    overrides_dir = covers_dir / "overrides"
    segmenter = PersonSegmenter(model_path, "image")
    prepared = []
    try:
        for spec in COVERS.values():
            print(f"{spec.id}: menyiapkan {sources[spec.id].name} ...")
            image = _read_image(sources[spec.id])
            prepared.append(prepare_cover(spec, image, segmenter, overrides_dir, cache_dir))
    finally:
        segmenter.close()
    preview_path = cache_dir / "prepare_preview.png"
    cv2.imwrite(str(preview_path), build_preview(prepared))
    print(f"Selesai. Cek hasilnya di {preview_path}")


def prepare_cover(
    spec: CoverSpec,
    image: np.ndarray,
    segmenter: PersonSegmenter,
    overrides_dir: Path,
    cache_dir: Path,
) -> PreparedCover:
    artist = _artist_mask(spec, image, segmenter, overrides_dir)
    fill_mask = np.maximum(artist, _regions_mask(spec.keep, image.shape[:2]))
    plate = _plate(spec, image, fill_mask, overrides_dir)
    overlays = {region.name: _crop_region(image, region) for region in spec.keep}
    stats = _stats(spec, image, artist, fill_mask, plate)

    cv2.imwrite(str(cache_dir / f"{spec.id}_plate.png"), plate)
    cv2.imwrite(str(cache_dir / f"{spec.id}_mask.png"), (artist * 255).astype(np.uint8))
    for name, overlay in overlays.items():
        cv2.imwrite(str(cache_dir / f"{spec.id}_{name}.png"), overlay)
    (cache_dir / f"{spec.id}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return PreparedCover(spec, image, fill_mask, plate, overlays)


def silhouette_hex(image: np.ndarray, mask: np.ndarray) -> str:
    pixels = image[mask > 0.5]
    luminance = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY).reshape(-1)
    darkest = pixels[luminance <= np.percentile(luminance, SILHOUETTE_PERCENTILE)]
    return bgr_to_hex(tuple(darkest.mean(axis=0)))


def trail_hex(plate: np.ndarray) -> str:
    height, width = plate.shape[:2]
    left_middle = plate[height // 3 : 2 * height // 3, : width // 3]
    color = np.clip(left_middle.reshape(-1, 3).mean(axis=0) * TRAIL_BRIGHTEN, 0, 255)
    return bgr_to_hex(tuple(color))


def build_preview(prepared: list[PreparedCover]) -> np.ndarray:
    width = PREVIEW_LABEL + PREVIEW_TILE * len(PREVIEW_COLUMNS)
    height = PREVIEW_HEADER + PREVIEW_TILE * len(prepared)
    canvas = np.full((height, width, 3), 32, np.uint8)
    for column, title in enumerate(PREVIEW_COLUMNS):
        x = PREVIEW_LABEL + column * PREVIEW_TILE + 8
        cv2.putText(canvas, title, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
    for row, cover in enumerate(prepared):
        y = PREVIEW_HEADER + row * PREVIEW_TILE
        cv2.putText(canvas, cover.spec.id, (8, y + PREVIEW_TILE // 2), 0, 0.8, (40, 190, 255), 2)
        tiles = (
            cover.image,
            _mask_visual(cover.image, cover.fill_mask),
            cover.plate,
            _overlay_visual(cover),
        )
        for column, tile in enumerate(tiles):
            x = PREVIEW_LABEL + column * PREVIEW_TILE
            canvas[y : y + PREVIEW_TILE, x : x + PREVIEW_TILE] = cv2.resize(
                tile, (PREVIEW_TILE, PREVIEW_TILE), interpolation=cv2.INTER_AREA
            )
    return canvas


def _locate_covers(covers_dir: Path) -> dict[str, Path]:
    found = {cid: find_cover_file(covers_dir, spec.file) for cid, spec in COVERS.items()}
    missing = [COVERS[cid].file for cid, path in found.items() if path is None]
    if missing:
        expected = ", ".join(spec.file for spec in COVERS.values())
        raise CoverFileError(
            f"File cover belum lengkap di '{covers_dir}'. Yang belum ada: {', '.join(missing)}. "
            f"Taruh 8 gambar cover di folder assets/covers dengan nama {expected} "
            "(.jpeg juga boleh untuk file .jpg), lihat assets/covers/README.md."
        )
    return {cid: path for cid, path in found.items() if path is not None}


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise CoverFileError(f"File '{path}' tidak bisa dibaca sebagai gambar. Coba simpan ulang.")
    return image


def _read_override(path: Path, shape: tuple[int, int], flags: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    image = cv2.imread(str(path), flags)
    if image is None:
        raise PrepareError(f"File override '{path}' tidak bisa dibaca. Simpan ulang sebagai PNG.")
    height, width = shape
    found_height, found_width = image.shape[:2]
    if (
        abs(found_width / found_height - width / height)
        > OVERRIDE_ASPECT_TOLERANCE * width / height
    ):
        raise PrepareError(
            f"Perbandingan sisi '{path.name}' ({found_width}×{found_height}) harus sama dengan "
            f"cover-nya ({width}×{height}). Potong atau export ulang dengan bentuk yang sama."
        )
    print(f"  pakai override {path.name}")
    if (found_height, found_width) == shape:
        return image
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)


def _artist_mask(
    spec: CoverSpec, image: np.ndarray, segmenter: PersonSegmenter, overrides_dir: Path
) -> np.ndarray:
    height, width = image.shape[:2]
    erase = _read_override(
        overrides_dir / f"{spec.id}_erase.png", (height, width), cv2.IMREAD_GRAYSCALE
    )
    if erase is not None:
        return (erase > 127).astype(np.float32)
    person = (segmenter.segment(image) > ARTIST_THRESHOLD).astype(np.uint8)
    dilate_frac = spec.params.get("artist_dilate_frac", ARTIST_DILATE_FRAC)
    radius = max(1, round(dilate_frac * max(height, width)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(person, kernel).astype(np.float32)


def _region_rect(box: tuple[float, float, float, float], shape: tuple[int, int]) -> Rect:
    height, width = shape
    return Rect(0, 0, width, height).sub(pad_box(box))


def _regions_mask(regions: tuple[Region, ...], shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, np.float32)
    for region in regions:
        rect = _region_rect(region.box, shape)
        mask[rect.y : rect.y1, rect.x : rect.x1] = 1.0
    return mask


def _crop_region(image: np.ndarray, region: Region) -> np.ndarray:
    rect = _region_rect(region.box, image.shape[:2])
    return image[rect.y : rect.y1, rect.x : rect.x1].copy()


def _plate(
    spec: CoverSpec, image: np.ndarray, fill_mask: np.ndarray, overrides_dir: Path
) -> np.ndarray:
    override = _read_override(
        overrides_dir / f"{spec.id}_plate.png", image.shape[:2], cv2.IMREAD_COLOR
    )
    if override is not None:
        # Hand-made or AI plates often keep the label, which would show beside the overlay.
        return _filled_plate(spec, override, _regions_mask(spec.keep, image.shape[:2]))
    if spec.plate.startswith("solid:"):
        return np.full_like(image, hex_to_bgr(spec.plate.removeprefix("solid:")))
    return _filled_plate(spec, image, fill_mask)


def _filled_plate(spec: CoverSpec, image: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
    filled = normalized_fill(image, 1.0 - fill_mask)
    blurred = cv2.GaussianBlur(filled, (0, 0), PLATE_BLUR_SIGMA)
    # A slightly soft edge keeps the blur boundary from showing as a seam.
    alpha = cv2.GaussianBlur(fill_mask, (0, 0), PLATE_SEAM_SIGMA)[..., None]
    plate = np.clip(filled * (1 - alpha) + blurred * alpha, 0, 255).astype(np.uint8)
    background = fill_mask < 0.5
    grain = estimate_grain(image, background.astype(np.float32)) if background.any() else 0.0
    rng = np.random.default_rng(zlib.crc32(spec.id.encode()))
    return add_grain(plate, grain, GrainTexture(rng), alpha[..., 0])


def _stats(
    spec: CoverSpec,
    image: np.ndarray,
    artist: np.ndarray,
    fill_mask: np.ndarray,
    plate: np.ndarray,
) -> dict:
    background = 1.0 - fill_mask
    has_artist = bool((artist > 0.5).any())
    has_background = bool((background > 0.5).any())
    stats: dict = {
        "subject": lab_stats(image, artist if has_artist else None).to_dict(),
        "background": lab_stats(image, background if has_background else None).to_dict(),
        "grain": estimate_grain(image, background) if has_background else 0.0,
    }
    if spec.look == "blur_silhouette":
        stats["silhouette_hex"] = (
            silhouette_hex(image, artist) if has_artist else spec.params["silhouette_fallback"]
        )
    if spec.look == "ghost_profile":
        stats["trail_hex"] = trail_hex(plate)
    if spec.photo is not None:
        photo = _region_rect(spec.photo, image.shape[:2])
        photo_pixels = image[photo.y : photo.y1, photo.x : photo.x1]
        stats["photo"] = lab_stats(photo_pixels).to_dict()
    return stats


def _mask_visual(image: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
    dimmed = (image * 0.35).astype(np.uint8)
    red = np.zeros_like(image)
    red[..., 2] = 255
    alpha = (fill_mask * 0.6)[..., None]
    return (dimmed * (1 - alpha) + red * alpha).astype(np.uint8)


def _overlay_visual(cover: PreparedCover) -> np.ndarray:
    canvas = np.full_like(cover.image, 70)
    for region in cover.spec.keep:
        rect = _region_rect(region.box, cover.image.shape[:2])
        canvas[rect.y : rect.y1, rect.x : rect.x1] = cover.overlays[region.name]
    return canvas
