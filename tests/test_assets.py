import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from coverstamp.covers.assets import AssetsMissingError, load_assets
from coverstamp.covers.spec import COVERS


def write_fake_cache(cache: Path, cover_id: str, size: tuple[int, int]) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cache / f"{cover_id}_plate.png"), np.full((size[1], size[0], 3), 90, np.uint8))
    for region in COVERS[cover_id].keep:
        cv2.imwrite(str(cache / f"{cover_id}_{region.name}.png"), np.zeros((5, 8, 3), np.uint8))
    stats = {"subject": {"mean": [50, 0, 0], "std": [10, 2, 2]}, "grain": 3.0}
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
