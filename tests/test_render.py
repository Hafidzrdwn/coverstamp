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


def config_with_transition(kind: str) -> AppConfig:
    cfg = AppConfig()
    cfg.transition.kind = kind
    return cfg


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

    out = Renderer(fake_assets, config_with_transition("hardcut")).render(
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

    renderer = Renderer(fake_assets, config_with_transition("hardcut"))
    out = renderer.render(gray_frame(), 1.0, stack, None, None, None)

    bottom_only = out[120:180, 120:180].reshape(-1, 3).mean(axis=0)
    assert bottom_only == pytest.approx(fake_assets["c1"].plate[0, 0], abs=3)
    assert tuple(out[350, 450]) == (10, 10, 10)


def test_render_pastes_overlays(fake_assets: dict[str, CoverAssets]) -> None:
    stack = CoverStack(["c2"])
    rect = Rect(100, 100, 400, 300)
    stack.stamp(rect, 0.0)

    renderer = Renderer(fake_assets, config_with_transition("hardcut"))
    out = renderer.render(gray_frame(), 0.0, stack, None, None, None)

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


# These tests use covers whose looks add no random grain, so two renders can be compared.
def render_at(
    fake_assets: dict[str, CoverAssets], kind: str, t: float, stack: CoverStack
) -> np.ndarray:
    for cover in stack.items:
        cover.state.clear()
    return Renderer(fake_assets, config_with_transition(kind)).render(
        gray_frame(), t, stack, None, None, None
    )


def one_cover_stack() -> CoverStack:
    stack = CoverStack(["c6"])
    stack.stamp(Rect(100, 100, 400, 300), 0.0)
    return stack


def test_punch_grows_new_cover_from_its_center(fake_assets: dict[str, CoverAssets]) -> None:
    stack = one_cover_stack()

    fresh = render_at(fake_assets, "punch", 0.0, stack)
    settled = render_at(fake_assets, "punch", 1.0, stack)

    assert not np.array_equal(fresh[90:99, 120:480], gray_frame()[90:99, 120:480])
    assert not np.array_equal(fresh[401:410, 120:480], gray_frame()[401:410, 120:480])
    assert np.array_equal(fresh[:80], gray_frame()[:80])
    assert np.array_equal(settled[90:99], gray_frame()[90:99])
    assert np.array_equal(settled, render_at(fake_assets, "hardcut", 1.0, stack))


def test_flash_whitens_new_cover_area(fake_assets: dict[str, CoverAssets]) -> None:
    stack = one_cover_stack()

    flashed = render_at(fake_assets, "flash", 0.0, stack).astype(np.float32)
    plain = render_at(fake_assets, "hardcut", 0.0, stack).astype(np.float32)

    inside = (slice(100, 400), slice(100, 500))
    assert flashed[inside] == pytest.approx(0.2 * plain[inside] + 0.8 * 255, abs=1.5)
    assert np.array_equal(flashed[500:], plain[500:])


def test_transition_only_touches_newest_cover(fake_assets: dict[str, CoverAssets]) -> None:
    stack = CoverStack(["c6", "c2"])
    stack.stamp(Rect(100, 100, 400, 300), 0.0)
    stack.stamp(Rect(700, 300, 400, 300), 5.0)

    flashed = render_at(fake_assets, "flash", 5.0, stack)
    plain = render_at(fake_assets, "hardcut", 5.0, stack)

    assert np.array_equal(flashed[100:400, 100:500], plain[100:400, 100:500])
    assert not np.array_equal(flashed[300:600, 700:1100], plain[300:600, 700:1100])


def test_cover_hidden_under_newer_covers_is_not_rendered(
    fake_assets: dict[str, CoverAssets],
) -> None:
    stack = CoverStack(["c6", "c2"])
    stack.stamp(Rect(200, 200, 300, 200), 0.0)
    stack.stamp(Rect(100, 100, 600, 400), 1.0)

    Renderer(fake_assets, AppConfig()).render(gray_frame(), 1.0, stack, None, None, None)

    assert stack.items[0].state == {}
    assert stack.items[1].state != {}


@pytest.mark.parametrize("workers", [1, 4])
def test_parallel_render_matches_sequential(
    fake_assets: dict[str, CoverAssets], workers: int
) -> None:
    def spread_stack() -> CoverStack:
        stack = CoverStack(["c6", "c2", "c8", "c5"])
        for index, x in enumerate((50, 300, 550, 800)):
            stack.stamp(Rect(x, 100 + 40 * index, 400, 300), float(index))
        return stack

    renderer = Renderer(fake_assets, AppConfig(), workers=workers)
    out = renderer.render(gray_frame(), 5.0, spread_stack(), None, None, None)
    renderer.close()
    reference = Renderer(fake_assets, AppConfig(), workers=1)
    expected = reference.render(gray_frame(), 5.0, spread_stack(), None, None, None)

    assert np.array_equal(out, expected)
