import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from coverstamp.camera import FRAME_SIZE
from coverstamp.config import AppConfig, TransitionConfig
from coverstamp.covers.assets import CACHE_DIR, CoverAssets, load_assets
from coverstamp.covers.spec import COVERS
from coverstamp.fx.mask import solid_person
from coverstamp.geometry import center_rect, cover_fit
from coverstamp.render import Renderer
from coverstamp.stack import CoverStack
from coverstamp.tracking.face import FACE_MODEL, FaceLandmarks, FaceTracker
from coverstamp.tracking.models import MODELS_DIR, require_model
from coverstamp.tracking.segmenter import SEG_MODEL_FILES, PersonSegmenter

PREVIEW_CELL = (640, 360)
PREVIEW_COLUMNS = 4
PREVIEW_RECT_FRAC = 0.6
LABEL_COLOR = (40, 190, 255)


class PreviewError(Exception):
    pass


def render_preview(
    image_path: Path, cover_ids: list[str], out_path: Path, cfg: AppConfig | None = None
) -> Path:
    cfg = cfg or AppConfig()
    frame = _read_frame(image_path)
    assets = load_assets(CACHE_DIR, {cover_id: COVERS[cover_id] for cover_id in cover_ids})
    mask = None
    if any(COVERS[cover_id].needs_segmentation for cover_id in cover_ids):
        model = require_model(MODELS_DIR, SEG_MODEL_FILES[cfg.perf.seg_model])
        segmenter = PersonSegmenter(model, "image")
        try:
            mask = solid_person(segmenter.segment(frame))
        finally:
            segmenter.close()
    face = None
    if any(COVERS[cover_id].needs_face for cover_id in cover_ids):
        face_tracker = FaceTracker(require_model(MODELS_DIR, FACE_MODEL), "image")
        try:
            face = face_tracker.detect(frame)
        finally:
            face_tracker.close()
        if face is None:
            print("Wajah tidak terdeteksi di gambar ini, jadi elemen wajah c3/c4 tidak digambar.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), preview_grid(frame, mask, assets, cover_ids, cfg, face))
    return out_path


def preview_grid(
    frame: np.ndarray,
    mask: np.ndarray | None,
    assets: dict[str, CoverAssets],
    cover_ids: list[str],
    cfg: AppConfig,
    face: FaceLandmarks | None = None,
) -> np.ndarray:
    frame_h, frame_w = frame.shape[:2]
    rect = center_rect(frame_w, frame_h, PREVIEW_RECT_FRAC)
    # The preview checks how a cover looks once stamped, not the first frame of its entrance.
    renderer = Renderer(assets, replace(cfg, transition=TransitionConfig(kind="hardcut")))
    cells = []
    try:
        for cover_id in cover_ids:
            stack = CoverStack([cover_id])
            stack.stamp(rect, 0.0)
            rendered = renderer.render(frame, 0.0, stack, mask, face, rect)
            cells.append(
                _label(cv2.resize(rendered, PREVIEW_CELL, interpolation=cv2.INTER_AREA), cover_id)
            )
    finally:
        renderer.close()
    return _grid(cells)


def _read_frame(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR) if image_path.is_file() else None
    if image is None:
        raise PreviewError(
            f"Gambar '{image_path}' tidak ditemukan atau tidak bisa dibaca. "
            "Cek path-nya, misal --image samples/me.jpg."
        )
    width, height = FRAME_SIZE
    crop = cover_fit(image.shape[1], image.shape[0], width, height)
    image = image[crop.y : crop.y1, crop.x : crop.x1]
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _label(cell: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(cell, (0, 0), (64, 36), (20, 20, 20), -1)
    cv2.putText(cell, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.85, LABEL_COLOR, 2, cv2.LINE_AA)
    return cell


def _grid(cells: list[np.ndarray]) -> np.ndarray:
    columns = min(PREVIEW_COLUMNS, len(cells))
    rows = math.ceil(len(cells) / columns)
    blank = np.zeros_like(cells[0])
    padded = cells + [blank] * (rows * columns - len(cells))
    return np.vstack(
        [np.hstack(padded[row * columns : (row + 1) * columns]) for row in range(rows)]
    )
