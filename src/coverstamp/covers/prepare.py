import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from coverstamp.covers.spec import COVERS, CoverSpec, Region
from coverstamp.fx.color import bgr_to_hex, hex_to_bgr, lab_stats
from coverstamp.fx.compose import paste
from coverstamp.fx.fill import normalized_fill
from coverstamp.fx.texture import GrainTexture, add_grain, estimate_grain
from coverstamp.geometry import Rect, pad_box
from coverstamp.tracking.face import (
    CHIN,
    CHIN_CONTOUR,
    EYEBROWS,
    EYES,
    FACE_MODEL,
    FACE_OVAL,
    LIPS,
    NOSTRILS,
    WARP_LANDMARKS,
    FaceTracker,
    face_anchor_points,
    warp_points,
)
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
PREVIEW_COLUMNS = ("asli", "mask artis + region", "plate", "overlay + elemen")
PREVIEW_ANCHOR_COLOR = (255, 0, 255)
BANANA_HSV_LOW = (18, 151, 151)
BANANA_HSV_HIGH = (35, 255, 255)
GRABCUT_ITERATIONS = 5
# Chi-square, 3 degrees of freedom, 95%: the skin fit keeps pixels inside this squared distance.
SKIN_INLIER_DISTANCE2 = 7.81
SKIN_FIT_ROUNDS = 6
SKIN_VARIANCE_FLOOR = 1.0
STICKER_SKIN_DISTANCE = 4.0
STICKER_MORPH_SIZE = 3
STICKER_HOLE_AREA = 25
STICKER_HOLE_SKIN_DISTANCE = 2.5
STICKER_MIN_AREA = 30
STICKER_REACH = 1.15
STICKER_LIPS_MARGIN_FRAC = 0.07
STICKER_RIDGE_FRAC = 0.04
STICKER_CHIN_MARGIN_FRAC = 0.22
NOSE_RIDGE = (168, 6, 197, 195, 5, 4)
DRAFT_PREVIEW_DIM = 0.25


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
    elements: dict[str, tuple[np.ndarray, Rect]]
    face_points: np.ndarray | None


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
    face_model_path = require_model(models_dir, FACE_MODEL)
    cache_dir.mkdir(parents=True, exist_ok=True)
    overrides_dir = covers_dir / "overrides"
    segmenter = PersonSegmenter(model_path, "image")
    face_tracker = FaceTracker(face_model_path, "image")
    prepared = []
    try:
        for spec in COVERS.values():
            print(f"{spec.id}: menyiapkan {sources[spec.id].name} ...")
            image = _read_image(sources[spec.id])
            prepared.append(
                prepare_cover(spec, image, segmenter, overrides_dir, cache_dir, face_tracker)
            )
    finally:
        segmenter.close()
        face_tracker.close()
    preview_path = cache_dir / "prepare_preview.png"
    cv2.imwrite(str(preview_path), build_preview(prepared))
    print(f"Selesai. Cek hasilnya di {preview_path}")


def prepare_cover(
    spec: CoverSpec,
    image: np.ndarray,
    segmenter: PersonSegmenter,
    overrides_dir: Path,
    cache_dir: Path,
    face_tracker: FaceTracker | None = None,
) -> PreparedCover:
    artist = _artist_mask(spec, image, segmenter, overrides_dir)
    fill_mask = np.maximum(artist, _regions_mask(spec.keep, image.shape[:2]))
    plate = _plate(spec, image, fill_mask, overrides_dir)
    overlays = {region.name: _crop_region(image, region) for region in spec.keep}
    elements = {
        region.name: _cut_element(spec, region, image, overrides_dir) for region in spec.elements
    }
    face_points = _face_points(spec, image, face_tracker) if spec.needs_face else None
    if spec.look == "sticker_face" and face_points is not None:
        _prepare_stickers(spec, image, face_points, overrides_dir, cache_dir)
    stats = _stats(spec, image, artist, fill_mask, plate)
    if elements:
        stats["elements"] = {name: [rect.x, rect.y] for name, (_, rect) in elements.items()}

    cv2.imwrite(str(cache_dir / f"{spec.id}_plate.png"), plate)
    cv2.imwrite(str(cache_dir / f"{spec.id}_mask.png"), (artist * 255).astype(np.uint8))
    for name, overlay in overlays.items():
        cv2.imwrite(str(cache_dir / f"{spec.id}_{name}.png"), overlay)
    for name, (rgba, _) in elements.items():
        cv2.imwrite(str(cache_dir / f"{spec.id}_{name}.png"), rgba)
    if face_points is not None:
        face_json = json.dumps({"points": face_points.tolist()})
        (cache_dir / f"{spec.id}_face.json").write_text(face_json, encoding="utf-8")
    (cache_dir / f"{spec.id}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return PreparedCover(spec, image, fill_mask, plate, overlays, elements, face_points)


def skin_distance(image: np.ndarray, skin: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    sample = lab[skin > 0].astype(np.float64)
    mean, covariance = np.median(sample, axis=0), np.cov(sample.T)
    for _ in range(SKIN_FIT_ROUNDS):
        inverse = np.linalg.inv(covariance + np.eye(3) * SKIN_VARIANCE_FLOOR)
        offset = sample - mean
        inliers = sample[np.einsum("ij,jk,ik->i", offset, inverse, offset) < SKIN_INLIER_DISTANCE2]
        mean, covariance = inliers.mean(axis=0), np.cov(inliers.T)
    inverse = np.linalg.inv(covariance + np.eye(3) * SKIN_VARIANCE_FLOOR).astype(np.float32)
    offset = lab - mean.astype(np.float32)
    return np.sqrt(np.einsum("hwj,jk,hwk->hw", offset, inverse, offset))


def sticker_candidates(
    image: np.ndarray, area: np.ndarray, skin: np.ndarray, reach: np.ndarray
) -> np.ndarray:
    distance = skin_distance(image, skin)
    candidates = np.where((distance > STICKER_SKIN_DISTANCE) & (area > 0), 255, 0).astype(np.uint8)
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_OPEN, _ellipse(STICKER_MORPH_SIZE))
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, _ellipse(STICKER_MORPH_SIZE))
    _fill_sticker_holes(candidates, distance)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    columns, rows = np.round(centroids).astype(int).T
    keep = (stats[:, cv2.CC_STAT_AREA] >= STICKER_MIN_AREA) & (reach[rows, columns] > 0)
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _fill_sticker_holes(candidates: np.ndarray, distance: np.ndarray) -> None:
    gaps = (candidates == 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(gaps, connectivity=4)
    sizes = np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    mean_distance = np.bincount(labels.ravel(), distance.ravel(), count) / sizes
    fill = (sizes <= STICKER_HOLE_AREA) | (mean_distance > STICKER_HOLE_SKIN_DISTANCE)
    touches_border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    fill[touches_border] = False
    candidates[fill[labels] & (gaps > 0)] = 255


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
            _mask_visual(cover),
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


def _face_points(
    spec: CoverSpec, image: np.ndarray, face_tracker: FaceTracker | None
) -> np.ndarray:
    face = face_tracker.detect(image) if face_tracker is not None else None
    if face is not None:
        return face.points
    print(
        f"  peringatan: wajah di {spec.id} tidak terdeteksi, jadi dipakai anchor cadangan "
        "dari spec. Cek titik ungunya di prepare_preview.png."
    )
    height, width = image.shape[:2]
    return np.array(spec.face_anchors, np.float32) * np.float32((width, height))


def _cut_element(
    spec: CoverSpec, region: Region, image: np.ndarray, overrides_dir: Path
) -> tuple[np.ndarray, Rect]:
    height, width = image.shape[:2]
    rect = Rect(0, 0, width, height).sub(region.box)
    override = _read_override(
        overrides_dir / f"{spec.id}_{region.name}_mask.png", (height, width), cv2.IMREAD_GRAYSCALE
    )
    if override is None:
        alpha = ELEMENT_CUTTERS[region.name](image, rect)
    else:
        alpha = np.where(override[rect.y : rect.y1, rect.x : rect.x1] > 127, 255, 0)
    crop = image[rect.y : rect.y1, rect.x : rect.x1]
    return np.dstack([crop, alpha.astype(np.uint8)]), rect


def _full_alpha(image: np.ndarray, rect: Rect) -> np.ndarray:
    return np.full((rect.h, rect.w), 255, np.uint8)


def _yellow_alpha(image: np.ndarray, rect: Rect) -> np.ndarray:
    hsv = cv2.cvtColor(image[rect.y : rect.y1, rect.x : rect.x1], cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, BANANA_HSV_LOW, BANANA_HSV_HIGH)


def _grabcut_alpha(image: np.ndarray, rect: Rect) -> np.ndarray:
    height, width = image.shape[:2]
    # GrabCut learns the background from pixels outside the rect, so it needs a margin around it.
    margin = max(rect.w, rect.h) // 2
    outer = Rect(rect.x - margin, rect.y - margin, rect.w + 2 * margin, rect.h + 2 * margin)
    outer = outer.clip(width, height) or Rect(0, 0, width, height)
    crop = np.ascontiguousarray(image[outer.y : outer.y1, outer.x : outer.x1])
    labels = np.zeros(crop.shape[:2], np.uint8)
    inner = (rect.x - outer.x, rect.y - outer.y, rect.w, rect.h)
    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(
        crop,
        labels,
        inner,
        background_model,
        foreground_model,
        GRABCUT_ITERATIONS,
        cv2.GC_INIT_WITH_RECT,
    )
    foreground = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    alpha = np.where(foreground, 255, 0).astype(np.uint8)
    x, y = inner[0], inner[1]
    return alpha[y : y + rect.h, x : x + rect.w]


def _prepare_stickers(
    spec: CoverSpec,
    image: np.ndarray,
    face_points: np.ndarray,
    overrides_dir: Path,
    cache_dir: Path,
) -> None:
    detected = len(face_points) != 3
    draft_path = cache_dir / f"{spec.id}_stickers_draft.png"
    if detected:
        shape = image.shape[:2]
        area = _sticker_area(spec, face_points, shape)
        draft = sticker_candidates(
            image, area, _skin_sample(face_points, shape), _sticker_reach(face_points, shape)
        )
        cv2.imwrite(str(draft_path), draft)
        preview = np.where(draft[..., None] > 0, image, image * DRAFT_PREVIEW_DIM).astype(np.uint8)
        cv2.imwrite(str(cache_dir / f"{spec.id}_stickers_draft_preview.png"), preview)
    else:
        print(
            f"  peringatan: draft stiker {spec.id} butuh wajah yang terdeteksi. "
            f"Buat mask stiker manual seukuran cover sebagai overrides/{spec.id}_stickers_mask.png."
        )
    stickers_path = cache_dir / f"{spec.id}_stickers.png"
    override_name = f"{spec.id}_stickers_mask.png"
    override = _read_override(overrides_dir / override_name, image.shape[:2], cv2.IMREAD_GRAYSCALE)
    if override is None:
        stickers_path.unlink(missing_ok=True)
        if detected:
            print(
                f"  draft stiker ada di {draft_path}. Salin sebagai "
                f"assets/covers/overrides/{override_name} (bersihkan dulu kalau ada kulit ikut)."
            )
        return
    alpha = np.where(override > 127, 255, 0).astype(np.uint8)
    cv2.imwrite(str(stickers_path), np.dstack([image, alpha]))


def _sticker_area(spec: CoverSpec, face_points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    area = np.zeros(shape, np.uint8)
    expanded_oval = warp_points(face_points, spec.params["face_expand"])[len(WARP_LANDMARKS) :]
    _fill_hull(area, expanded_oval, 255)
    excluded = [*EYES, *EYEBROWS, NOSTRILS]
    if not spec.params["include_tongue_letters"]:
        excluded.append(LIPS + CHIN_CONTOUR)
    for indices in excluded:
        _fill_hull(area, face_points[list(indices)], 0)
    oval = face_points[list(FACE_OVAL)]
    width, height = np.ptp(oval, axis=0)
    lips = np.zeros(shape, np.uint8)
    _fill_hull(lips, face_points[list(LIPS)], 255)
    area[cv2.dilate(lips, _ellipse(_odd(2 * STICKER_LIPS_MARGIN_FRAC * width))) > 0] = 0
    ridge = np.round(face_points[list(NOSE_RIDGE)]).astype(np.int32)
    cv2.polylines(area, [ridge], False, 0, max(1, round(STICKER_RIDGE_FRAC * width)))
    if not spec.params["include_tongue_letters"]:
        area[max(0, int(face_points[CHIN][1] - STICKER_CHIN_MARGIN_FRAC * height)) :] = 0
    return area


def _skin_sample(face_points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    skin = np.zeros(shape, np.uint8)
    _fill_hull(skin, face_points[list(FACE_OVAL)], 255)
    for indices in (*EYES, *EYEBROWS, NOSTRILS, LIPS + CHIN_CONTOUR):
        _fill_hull(skin, face_points[list(indices)], 0)
    return skin


def _sticker_reach(face_points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    reach = np.zeros(shape, np.uint8)
    oval = face_points[list(FACE_OVAL)]
    center = oval.mean(axis=0)
    _fill_hull(reach, center + STICKER_REACH * (oval - center), 255)
    return reach


def _odd(size: float) -> int:
    return int(size) // 2 * 2 + 1


def _fill_hull(canvas: np.ndarray, points: np.ndarray, value: int) -> None:
    hull = cv2.convexHull(np.round(points).astype(np.int32))
    cv2.fillConvexPoly(canvas, hull, value)


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


ELEMENT_CUTTERS = {
    "eye_strip": _full_alpha,
    "banana": _yellow_alpha,
    "heart": _grabcut_alpha,
}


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


def _mask_visual(cover: PreparedCover) -> np.ndarray:
    dimmed = (cover.image * 0.35).astype(np.uint8)
    red = np.zeros_like(cover.image)
    red[..., 2] = 255
    alpha = (cover.fill_mask * 0.6)[..., None]
    visual = (dimmed * (1 - alpha) + red * alpha).astype(np.uint8)
    if cover.face_points is not None:
        anchors = cover.face_points
        if len(anchors) != 3:
            anchors = face_anchor_points(anchors)
        radius = max(3, cover.image.shape[1] // 80)
        for x, y in anchors:
            cv2.circle(visual, (round(x), round(y)), radius, PREVIEW_ANCHOR_COLOR, -1)
    return visual


def _overlay_visual(cover: PreparedCover) -> np.ndarray:
    canvas = np.full_like(cover.image, 70)
    for region in cover.spec.keep:
        rect = _region_rect(region.box, cover.image.shape[:2])
        canvas[rect.y : rect.y1, rect.x : rect.x1] = cover.overlays[region.name]
    for rgba, rect in cover.elements.values():
        paste(canvas, rgba[..., :3], rect.x, rect.y, rgba[..., 3].astype(np.float32) / 255.0)
    return canvas
