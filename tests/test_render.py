import numpy as np
import pytest

from coverstamp.config import AppConfig
from coverstamp.covers.assets import CoverAssets
from coverstamp.covers.spec import COVERS
from coverstamp.geometry import Rect, pad_box
from coverstamp.render import Renderer, box_thickness, cover_state, draw_box
from coverstamp.stack import CoverStack

GREEN_BGR = (20, 255, 57)
FRAME_SHAPE = (720, 1280, 3)


def gray_frame() -> np.ndarray:
    return np.full(FRAME_SHAPE, 128, np.uint8)


def test_draw_box_paints_outline_only() -> None:
    img = np.zeros((720, 1280, 3), np.uint8)

    draw_box(img, Rect(100, 100, 400, 300), "#39FF14", 2)

    assert tuple(img[100, 300]) == GREEN_BGR
    assert tuple(img[250, 100]) == GREEN_BGR
    assert tuple(img[250, 300]) == (0, 0, 0)


def test_box_thickness_scales_with_frame_width() -> None:
    assert box_thickness(1280) == 2
    assert box_thickness(640) == 2
    assert box_thickness(1920) == 3


def test_render_draws_cover_and_box(fake_assets: dict[str, CoverAssets]) -> None:
    frame = gray_frame()
    stack = CoverStack(["c1"])
    stack.stamp(Rect(100, 100, 400, 300), 0.0)

    out = Renderer(fake_assets, AppConfig()).render(
        frame, 0.0, stack, None, None, Rect(600, 200, 300, 200)
    )

    assert tuple(out[200, 750]) == GREEN_BGR
    assert not np.array_equal(out[100:400, 100:500], frame[100:400, 100:500])
    assert np.array_equal(out[500:, :], frame[500:, :])
    assert np.array_equal(frame, gray_frame())


def test_render_stacks_newer_cover_on_top(fake_assets: dict[str, CoverAssets]) -> None:
    fake_assets["c2"].plate[:] = (10, 10, 10)
    stack = CoverStack(["c1", "c2"])
    stack.stamp(Rect(100, 100, 400, 300), 0.0)
    stack.stamp(Rect(300, 200, 400, 300), 1.0)

    out = Renderer(fake_assets, AppConfig()).render(gray_frame(), 1.0, stack, None, None, None)

    bottom_only = out[120:180, 120:180].reshape(-1, 3).mean(axis=0)
    assert bottom_only == pytest.approx(fake_assets["c1"].plate[0, 0], abs=3)
    assert tuple(out[350, 450]) == (10, 10, 10)


def test_render_pastes_overlays(fake_assets: dict[str, CoverAssets]) -> None:
    stack = CoverStack(["c2"])
    rect = Rect(100, 100, 400, 300)
    stack.stamp(rect, 0.0)

    out = Renderer(fake_assets, AppConfig()).render(gray_frame(), 0.0, stack, None, None, None)

    overlay = stack.items[0].state["overlays"][0][1]
    center = (rect.y + overlay.y + overlay.h // 2, rect.x + overlay.x + overlay.w // 2)
    assert tuple(out[center]) == (250, 250, 250)


def test_cover_state_keeps_overlay_aspect(fake_assets: dict[str, CoverAssets]) -> None:
    state = cover_state(fake_assets["c6"], Rect(0, 0, 600, 200))

    assert state["plate"].shape == (200, 600, 3)
    for (image, rect, _alpha), region in zip(state["overlays"], COVERS["c6"].keep, strict=True):
        x0, y0, x1, y1 = pad_box(region.box)
        assert image.shape[:2] == (rect.h, rect.w)
        assert rect.w / rect.h == pytest.approx((x1 - x0) / (y1 - y0), rel=0.1)
