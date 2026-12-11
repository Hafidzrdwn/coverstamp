import cv2
import numpy as np
import pytest
from helpers import frontal_face_points

from coverstamp.covers.assets import CoverAssets, build_sticker_parts
from coverstamp.covers.looks import LOOKS, LookContext, head_side_light
from coverstamp.covers.spec import COVERS
from coverstamp.fx.color import hex_to_bgr
from coverstamp.geometry import Rect
from coverstamp.render import cover_state
from coverstamp.tracking.face import FaceLandmarks, warp_points

RECT = Rect(200, 100, 320, 240)
FRAME_SHAPE = (720, 1280, 3)


def context(
    assets: CoverAssets,
    mask: np.ndarray | None,
    frame: np.ndarray | None = None,
    rect: Rect = RECT,
) -> LookContext:
    if frame is None:
        frame = np.random.default_rng(1).integers(0, 255, FRAME_SHAPE, dtype=np.uint8)
    state = cover_state(assets, rect)
    return LookContext(
        frame=frame, mask=mask, face=None, rect=rect, assets=assets, state=state, t=0.0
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


def mask_at(x0: int, x1: int) -> np.ndarray:
    mask = np.zeros(FRAME_SHAPE[:2], np.float32)
    mask[150:320, x0:x1] = 1.0
    return mask


def test_ghost_profile_keeps_state(fake_assets: dict[str, CoverAssets]) -> None:
    assets = fake_assets["c5"]
    ctx = context(assets, mask_at(280, 440))
    first = LOOKS["ghost_profile"](ctx)
    ctx.mask = mask_at(360, 520)

    second = LOOKS["ghost_profile"](ctx)

    assert "trail" in ctx.state
    assert second.shape == first.shape
    left_behind = second[130, 110].astype(int)
    assert left_behind[2] > assets.plate[0, 0, 2] + 40


def test_ghost_profile_has_no_trail_while_still(fake_assets: dict[str, CoverAssets]) -> None:
    assets = fake_assets["c5"]
    ctx = context(assets, mask_at(280, 440))
    LOOKS["ghost_profile"](ctx)

    out = LOOKS["ghost_profile"](ctx)

    assert np.array_equal(out[5:40, 5:40], ctx.state["plate"][5:40, 5:40])


def test_night_blue_lags_behind_previous_frame(fake_assets: dict[str, CoverAssets]) -> None:
    assets = fake_assets["c7"]
    white = np.full(FRAME_SHAPE, 255, np.uint8)
    black = np.zeros(FRAME_SHAPE, np.uint8)
    lagged = context(assets, person_mask(), white)
    LOOKS["night_blue"](lagged)
    lagged.frame = black
    fresh = context(assets, person_mask(), black)

    after_white = LOOKS["night_blue"](lagged)[100:180, 120:200].mean()
    without_history = LOOKS["night_blue"](fresh)[100:180, 120:200].mean()

    assert after_white > without_history + 30


def test_night_blue_body_is_pale_blue(fake_assets: dict[str, CoverAssets]) -> None:
    white = np.full(FRAME_SHAPE, 255, np.uint8)

    out = LOOKS["night_blue"](context(fake_assets["c7"], person_mask(), white))

    body = out[100:180, 120:200].reshape(-1, 3).mean(axis=0)
    assert body[0] > body[2] and body.mean() > 180


def test_passport_vintage_softens_and_warms(fake_assets: dict[str, CoverAssets]) -> None:
    rect = Rect(100, 50, 900, 600)
    mask = np.zeros(FRAME_SHAPE[:2], np.float32)
    mask[100:600, 300:900] = 1.0
    noise = np.random.default_rng(2).integers(0, 255, FRAME_SHAPE, dtype=np.uint8)

    out = LOOKS["passport_vintage"](context(fake_assets["c1"], mask, noise, rect))

    assert out.shape == (600, 900, 3)
    body = out[150:450, 300:700]
    source = noise[200:500, 400:800]
    assert cv2.Laplacian(body, cv2.CV_32F).var() < 0.1 * cv2.Laplacian(source, cv2.CV_32F).var()
    lab = cv2.cvtColor(body.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    assert 5 < lab[..., 1].mean() < 14


def two_tone_frame() -> np.ndarray:
    frame = np.full(FRAME_SHAPE, 60, np.uint8)
    frame[:, 600:] = 180
    return frame


def passport_body_lightness(fake_assets: dict[str, CoverAssets]) -> np.ndarray:
    rect = Rect(100, 50, 900, 600)
    mask = np.zeros(FRAME_SHAPE[:2], np.float32)
    mask[100:600, 300:900] = 1.0
    out = LOOKS["passport_vintage"](context(fake_assets["c1"], mask, two_tone_frame(), rect))
    body = out[150:450, 250:750]
    return cv2.cvtColor(body.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)[..., 0]


def test_passport_vintage_keeps_cover_brightness(fake_assets: dict[str, CoverAssets]) -> None:
    target_l = fake_assets["c1"].stats["subject"]["mean"][0]

    assert passport_body_lightness(fake_assets).mean() == pytest.approx(target_l, abs=2.0)


def test_passport_vintage_raises_body_contrast(fake_assets: dict[str, CoverAssets]) -> None:
    target_std = fake_assets["c1"].stats["subject"]["std"][0]

    assert passport_body_lightness(fake_assets).std() > 1.3 * target_std


@pytest.mark.parametrize("cover_id", ["c1", "c5"])
def test_body_edge_shows_no_camera_halo(fake_assets: dict[str, CoverAssets], cover_id: str) -> None:
    assets = fake_assets[cover_id]
    white = np.full(FRAME_SHAPE, 255, np.uint8)
    ctx = context(assets, person_mask(), white)

    out = LOOKS[assets.spec.look](ctx)

    just_outside = out[100:170, 76:78].reshape(-1, 3).mean(axis=0)
    plate = ctx.state["plate"][100:170, 76:78].reshape(-1, 3).mean(axis=0)
    assert np.abs(just_outside - plate).max() < 5


def face_at_cover_anchors(assets: CoverAssets, rect: Rect) -> FaceLandmarks:
    anchors = assets.face_points + np.float32((rect.x, rect.y))
    points = np.zeros((478, 2), np.float32)
    points[[33, 133]] = anchors[0]
    points[[362, 263]] = anchors[1]
    points[152] = anchors[2]
    return FaceLandmarks(points)


def element_pixel_count(out: np.ndarray, assets: CoverAssets) -> int:
    color = next(iter(assets.elements.values()))[0, 0, :3]
    return int(np.all(out == color, axis=2).sum())


def test_paper_collage_without_face_skips_elements(fake_assets: dict[str, CoverAssets]) -> None:
    out = LOOKS["paper_collage"](context(fake_assets["c4"], person_mask()))

    assert element_pixel_count(out, fake_assets["c4"]) == 0


def test_paper_collage_places_elements_on_face(fake_assets: dict[str, CoverAssets]) -> None:
    assets = fake_assets["c4"]
    ctx = context(assets, person_mask())
    ctx.face = face_at_cover_anchors(assets, RECT)

    out = LOOKS["paper_collage"](ctx)

    for name, (x, y) in assets.stats["elements"].items():
        assert np.array_equal(out[y + 4, x + 5], assets.elements[name][4, 5, :3])
    assert element_pixel_count(out, assets) == 80 * len(assets.elements)


def test_paper_collage_pastes_printed_body_on_paper(fake_assets: dict[str, CoverAssets]) -> None:
    frame = np.full(FRAME_SHAPE, 90, np.uint8)

    out = LOOKS["paper_collage"](context(fake_assets["c4"], person_mask(), frame))

    body = out[80:180, 110:210].astype(np.float32)
    assert body.mean() == pytest.approx(90, abs=3)
    assert body.std() > 5
    paper = np.all(out == hex_to_bgr("#FBF9F4"), axis=2)
    rows, cols = np.nonzero(paper)
    assert paper.any()
    assert rows.min() >= 40 and rows.max() <= 230
    assert cols.min() >= 70 and cols.max() <= 250


def test_sticker_face_without_face_draws_no_stickers(fake_assets: dict[str, CoverAssets]) -> None:
    assets = with_stickers(fake_assets["c3"])

    out = LOOKS["sticker_face"](context(assets, person_mask()))

    assert out.shape == (RECT.h, RECT.w, 3)
    assert not np.all(out == STICKER_BGR, axis=2).any()


STICKER_BGR = (255, 0, 255)


def with_stickers(assets: CoverAssets) -> CoverAssets:
    points = frontal_face_points((150.0, 120.0), 60.0)
    stickers = np.zeros((300, 300, 4), np.uint8)
    stickers[100:120, 130:160] = (*STICKER_BGR, 255)
    params = assets.spec.params
    assets.face_points = points
    assets.stickers = stickers
    assets.sticker_parts = build_sticker_parts(
        stickers,
        points,
        params["sticker_max_radius"],
        params["sticker_scale"],
        params["sticker_gap"],
    )
    return assets


def test_sticker_face_pastes_each_sticker_whole_at_its_face_anchor(
    fake_assets: dict[str, CoverAssets],
) -> None:
    assets = with_stickers(fake_assets["c3"])
    ctx = context(assets, person_mask())
    ctx.face = FaceLandmarks(assets.face_points + np.float32((RECT.x, RECT.y)))

    out = LOOKS["sticker_face"](ctx)

    assert assets.sticker_parts is not None
    part = assets.sticker_parts[0]
    anchor = part.weights @ warp_points(assets.face_points)[part.triangle]
    scale = assets.spec.params["sticker_scale"]
    rows, cols = np.nonzero(np.all(out == STICKER_BGR, axis=2))
    assert (cols.min() + cols.max()) / 2 == pytest.approx(anchor[0], abs=1.5)
    assert (rows.min() + rows.max()) / 2 == pytest.approx(anchor[1], abs=1.5)
    assert cols.max() + 1 - cols.min() == pytest.approx(30 * scale, abs=2)
    assert rows.max() + 1 - rows.min() == pytest.approx(20 * scale, abs=2)


def test_sticker_face_uses_anchors_when_cover_face_was_not_found(
    fake_assets: dict[str, CoverAssets],
) -> None:
    assets = with_stickers(fake_assets["c3"])
    assets.face_points = np.array(assets.spec.face_anchors, np.float32) * 300
    assets.sticker_parts = None
    ctx = context(assets, person_mask())
    face = np.zeros((478, 2), np.float32)
    face[[33, 133]] = assets.face_points[0] + (RECT.x, RECT.y)
    face[[362, 263]] = assets.face_points[1] + (RECT.x, RECT.y)
    face[152] = assets.face_points[2] + (RECT.x, RECT.y)
    ctx.face = FaceLandmarks(face)

    out = LOOKS["sticker_face"](ctx)

    assert np.all(out[102:118, 132:158] == STICKER_BGR)


def test_sticker_face_keeps_sticker_shape_on_narrower_face(
    fake_assets: dict[str, CoverAssets],
) -> None:
    assets = with_stickers(fake_assets["c3"])
    points = assets.face_points.copy()
    center_x = points[:, 0].mean()
    points[:, 0] = center_x + 0.6 * (points[:, 0] - center_x)
    ctx = context(assets, person_mask())
    ctx.face = FaceLandmarks(points + np.float32((RECT.x, RECT.y)))

    out = LOOKS["sticker_face"](ctx)

    rows, cols = np.nonzero(np.all(out == STICKER_BGR, axis=2))
    width, height = cols.max() - cols.min() + 1, rows.max() - rows.min() + 1
    assert width / height == pytest.approx(30 / 20, rel=0.15)


def face_scaled(points: np.ndarray, scale: float) -> FaceLandmarks:
    center = points.mean(axis=0)
    return FaceLandmarks(center + scale * (points - center) + np.float32((RECT.x, RECT.y)))


def test_sticker_face_rewarps_stickers_when_face_grows(
    fake_assets: dict[str, CoverAssets],
) -> None:
    assets = with_stickers(fake_assets["c3"])
    ctx = context(assets, person_mask())
    ctx.face = face_scaled(assets.face_points, 1.0)
    small = np.all(LOOKS["sticker_face"](ctx) == STICKER_BGR, axis=2).sum()

    ctx.face = face_scaled(assets.face_points, 1.5)
    large = np.all(LOOKS["sticker_face"](ctx) == STICKER_BGR, axis=2).sum()

    assert large > 1.8 * small


def test_paper_collage_cuts_the_body_inside_the_mask_edge(
    fake_assets: dict[str, CoverAssets],
) -> None:
    frame = np.full(FRAME_SHAPE, (255, 120, 0), np.uint8)
    frame[153:317, 283:437] = 90

    out = LOOKS["paper_collage"](context(fake_assets["c4"], person_mask(), frame)).astype(int)

    wall = out[..., 0] - out[..., 2] > 100
    assert not wall.any()
    assert out[100:180, 120:200].mean() == pytest.approx(90, abs=4)
