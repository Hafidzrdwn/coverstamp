import numpy as np
import pytest

from coverstamp.covers.assets import CoverAssets
from coverstamp.covers.spec import COVERS

FAKE_SIZE = (300, 300)
FAKE_PLATE_BGR = (200, 80, 120)
FAKE_OVERLAY_VALUE = 250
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
    return CoverAssets(
        spec=spec,
        size=FAKE_SIZE,
        plate=np.full((height, width, 3), FAKE_PLATE_BGR, np.uint8),
        overlays={r.name: np.full((12, 24, 3), FAKE_OVERLAY_VALUE, np.uint8) for r in spec.keep},
        stats=stats,
    )


@pytest.fixture
def fake_assets() -> dict[str, CoverAssets]:
    return {cover_id: fake_cover_assets(cover_id) for cover_id in COVERS}
