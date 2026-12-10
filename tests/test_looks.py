import numpy as np
import pytest

from coverstamp.covers.assets import CoverAssets
from coverstamp.covers.looks import LOOKS, LookContext, head_side_light
from coverstamp.covers.spec import COVERS
from coverstamp.fx.color import hex_to_bgr
from coverstamp.geometry import Rect
from coverstamp.render import cover_state

RECT = Rect(200, 100, 320, 240)
FRAME_SHAPE = (720, 1280, 3)


def context(
    assets: CoverAssets, mask: np.ndarray | None, frame: np.ndarray | None = None
) -> LookContext:
    if frame is None:
        frame = np.random.default_rng(1).integers(0, 255, FRAME_SHAPE, dtype=np.uint8)
    state = cover_state(assets, RECT)
    return LookContext(
        frame=frame, mask=mask, face=None, rect=RECT, assets=assets, state=state, t=0.0
    )


def person_mask() -> np.ndarray:
    mask = np.zeros(FRAME_SHAPE[:2], np.float32)
    mask[150:320, 280:440] = 1.0
    return mask


def test_looks_cover_every_spec_look() -> None:
    assert {spec.look for spec in COVERS.values()} <= set(LOOKS)


@pytest.mark.parametrize("cover_id", list(COVERS))
@pytest.mark.parametrize("mask_kind", ["none", "zeros"])
def test_look_returns_cover_sized_image(
    fake_assets: dict[str, CoverAssets], cover_id: str, mask_kind: str
) -> None:
    mask = None if mask_kind == "none" else np.zeros(FRAME_SHAPE[:2], np.float32)
    assets = fake_assets[cover_id]

    out = LOOKS[assets.spec.look](context(assets, mask))

    assert out.dtype == np.uint8
    assert out.shape == (RECT.h, RECT.w, 3)


def test_plate_only_is_resized_plate(fake_assets: dict[str, CoverAssets]) -> None:
    out = LOOKS["plate_only"](context(fake_assets["c1"], None))

    assert np.all(out == fake_assets["c1"].plate[0, 0])


def test_look_does_not_modify_cached_plate(fake_assets: dict[str, CoverAssets]) -> None:
    ctx = context(fake_assets["c2"], person_mask())
    before = ctx.state["plate"].copy()

    LOOKS["blur_silhouette"](ctx)

    assert np.array_equal(ctx.state["plate"], before)


def test_blur_silhouette_paints_dark_person(fake_assets: dict[str, CoverAssets]) -> None:
    out = LOOKS["blur_silhouette"](context(fake_assets["c2"], person_mask()))

    person = out[100:180, 120:200].reshape(-1, 3).mean(axis=0)
    background = out[5:30, 5:30].reshape(-1, 3).mean(axis=0)
    assert person.max() < 40
    assert background == pytest.approx(fake_assets["c2"].plate[0, 0], abs=4)


def dark_gradient_frame() -> np.ndarray:
    rows = np.linspace(20, 90, FRAME_SHAPE[0], dtype=np.float32)[:, None]
    gray = np.repeat(rows, FRAME_SHAPE[1], axis=1).astype(np.uint8)
    return np.dstack([gray, gray, gray])


def test_red_sidelight_lights_a_dark_person_from_the_left(
    fake_assets: dict[str, CoverAssets],
) -> None:
    out = LOOKS["red_sidelight"](context(fake_assets["c8"], person_mask(), dark_gradient_frame()))

    left = out[60:210, 85:95, 2]
    right = out[60:210, 225:235, 2]
    red = hex_to_bgr("#DE2127")[2]
    assert left.max() > 0.8 * red
    assert right.max() < 0.3 * red


def test_head_side_light_ignores_wide_shoulders() -> None:
    mask = np.zeros((240, 320), np.float32)
    mask[0:100, 100:160] = 1.0
    mask[100:240, 20:300] = 1.0

    light = head_side_light(mask, falloff_end=0.65, light_min=0.15, head_frac=0.35)

    assert light[100] == pytest.approx(1.0)
    assert light[100 + round(0.65 * 60)] == pytest.approx(0.15, abs=0.01)
    assert light[20] == pytest.approx(1.0)
    assert light[300] == pytest.approx(0.15)


def test_head_side_light_without_person_is_flat() -> None:
    light = head_side_light(np.zeros((10, 20), np.float32), 0.65, 0.15, 0.35)

    assert np.all(light == 1.0)


def test_mini_tv_shows_camera_inside_photo_area(fake_assets: dict[str, CoverAssets]) -> None:
    assets = fake_assets["c6"]
    frame = np.full(FRAME_SHAPE, 30, np.uint8)

    out = LOOKS["mini_tv_warm"](context(assets, None, frame))

    photo = Rect(0, 0, RECT.w, RECT.h).sub(assets.spec.photo)
    center = out[photo.y + photo.h // 2, photo.x + photo.w // 2]
    assert not np.array_equal(center, assets.plate[0, 0])
    assert np.array_equal(out[2, 2], assets.plate[0, 0])
