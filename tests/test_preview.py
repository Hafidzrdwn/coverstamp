import numpy as np
import pytest

from coverstamp.config import AppConfig
from coverstamp.covers.assets import CoverAssets
from coverstamp.covers.preview import PREVIEW_CELL, preview_grid


def test_preview_grid_has_two_rows_of_four(fake_assets: dict[str, CoverAssets]) -> None:
    frame = np.full((720, 1280, 3), 128, np.uint8)

    grid = preview_grid(frame, None, fake_assets, list(fake_assets), AppConfig())

    cell_w, cell_h = PREVIEW_CELL
    assert grid.shape == (2 * cell_h, 4 * cell_w, 3)


def test_preview_grid_single_cover(fake_assets: dict[str, CoverAssets]) -> None:
    frame = np.full((720, 1280, 3), 128, np.uint8)

    grid = preview_grid(frame, None, fake_assets, ["c6"], AppConfig())

    cell_w, cell_h = PREVIEW_CELL
    assert grid.shape == (cell_h, cell_w, 3)
    assert not np.all(grid == 128)


def config_with_transition(kind: str) -> AppConfig:
    cfg = AppConfig()
    cfg.transition.kind = kind
    return cfg


@pytest.mark.parametrize("kind", ["punch", "flash"])
def test_preview_shows_covers_settled_whatever_the_transition(
    fake_assets: dict[str, CoverAssets], kind: str
) -> None:
    frame = np.full((720, 1280, 3), 128, np.uint8)
    settled = preview_grid(frame, None, fake_assets, ["c6"], config_with_transition("hardcut"))

    grid = preview_grid(frame, None, fake_assets, ["c6"], config_with_transition(kind))

    assert np.array_equal(grid, settled)
