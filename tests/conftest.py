import numpy as np
import pytest

from coverstamp.covers.assets import CoverAssets
from coverstamp.covers.spec import COVERS

FAKE_SIZE = (300, 300)
FAKE_PLATE_BGR = (200, 80, 120)
FAKE_OVERLAY_VALUE = 250
FAKE_ELEMENT_BGR = (0, 255, 0)
FAKE_LAB = {"mean": [45.0, 12.0, 8.0], "std": [18.0, 6.0, 6.0]}


def fake_cover_assets(cover_id: str) -> CoverAssets:
    spec = COVERS[cover_id]
    width, height = FAKE_SIZE
    stats = {"subject": FAKE_LAB, "background": FAKE_LAB, "grain": 2.0}
    if spec.look == "blur_silhouette":
        stats["silhouette_hex"] = "#0B0A05"
    if spec.look == "ghost_profile":
        stats["trail_hex"] = "#FF7526"
    if spec.photo is not None:
        stats["photo"] = FAKE_LAB
    elements = {r.name: fake_element() for r in spec.elements}
    if elements:
        stats["elements"] = {
            r.name: [round(r.box[0] * width), round(r.box[1] * height)] for r in spec.elements
        }
    face_points = None
    if spec.face_anchors is not None:
        face_points = np.array(spec.face_anchors, np.float32) * np.float32(FAKE_SIZE)
    return CoverAssets(
        spec=spec,
        size=FAKE_SIZE,
        plate=np.full((height, width, 3), FAKE_PLATE_BGR, np.uint8),
        overlays={r.name: np.full((12, 24, 3), FAKE_OVERLAY_VALUE, np.uint8) for r in spec.keep},
        elements=elements,
        stats=stats,
        face_points=face_points,
    )


def fake_element() -> np.ndarray:
    element = np.zeros((8, 10, 4), np.uint8)
    element[:] = (*FAKE_ELEMENT_BGR, 255)
    return element


@pytest.fixture
def fake_assets() -> dict[str, CoverAssets]:
    return {cover_id: fake_cover_assets(cover_id) for cover_id in COVERS}
