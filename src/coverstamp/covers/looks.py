import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from coverstamp.covers.assets import CoverAssets, StickerPart
from coverstamp.fx.color import (
    LabStats,
    color_transfer,
    contrast,
    duotone,
    hex_to_bgr,
    stretch_levels,
)
from coverstamp.fx.compose import alpha_over, feather, inner_feather, paste
from coverstamp.fx.texture import GrainTexture, add_color_noise, add_grain, motion_blur
from coverstamp.fx.trail import GhostTrail
from coverstamp.fx.warp import paste_affine, similarity_from_points, warp_sprite
from coverstamp.geometry import Rect, cover_fit
from coverstamp.tracking.face import FaceLandmarks, face_anchor_points, warp_points

PERSON_THRESHOLD = 0.5
# Torn-paper edge: grain size in px and how far (relative to the soft edge) it pushes the cut.
PAPER_JAG_SIGMA = 1.5
PAPER_JAG_AMPLITUDE = 0.35
# Warped stickers are reused until the face scale or tilt moves past these; nobody sees a
# 2% size step, and re-warping every sticker each frame costs more than the rest of the look.
STICKER_RESCALE_TOLERANCE = 0.02
STICKER_ROTATE_TOLERANCE = math.radians(1.5)


@dataclass
class LookContext:
    frame: np.ndarray
    mask: np.ndarray | None
    face: FaceLandmarks | None
    rect: Rect
    assets: CoverAssets
    state: dict[str, Any]
    t: float


LookFn = Callable[[LookContext], np.ndarray]


def plate_only(ctx: LookContext) -> np.ndarray:
    return ctx.state["plate"].copy()


def passport_vintage(ctx: LookContext) -> np.ndarray:
    params = ctx.assets.spec.params
    rect = ctx.rect
    scale = min(1.0, params["process_long_side"] / max(rect.w, rect.h))
    size = (max(1, round(rect.w * scale)), max(1, round(rect.h * scale)))
    if ctx.state.get("small_plate") is None or ctx.state["small_plate"].shape[1::-1] != size:
        ctx.state["small_plate"] = cv2.resize(
            ctx.state["plate"], size, interpolation=cv2.INTER_AREA
        )
    out = ctx.state["small_plate"].copy()
    mask = cv2.resize(_window_mask(ctx), size, interpolation=cv2.INTER_AREA)
    if mask.any():
        window = cv2.resize(_window(ctx), size, interpolation=cv2.INTER_AREA)
        target = LabStats.from_dict(ctx.assets.stats["subject"])
        person = color_transfer(window, target, params["transfer_strength"], mask)
        person = contrast(person, params["contrast"], mask)
        blur_sigma = params["blur_px"] * size[0] / ctx.assets.size[0]
        person = cv2.GaussianBlur(person, (0, 0), blur_sigma)
        out = alpha_over(out, person, inner_feather(mask, params["feather_frac"] * size[0]))
    out = add_grain(out, params["grain_sigma"], _grain(ctx))
    return cv2.resize(out, (rect.w, rect.h), interpolation=cv2.INTER_LINEAR)


def ghost_profile(ctx: LookContext) -> np.ndarray:
    params = ctx.assets.spec.params
    out = plate_only(ctx)
    mask = _window_mask(ctx)
    if "trail" not in ctx.state:
        ctx.state["trail"] = GhostTrail(params["trail_decay"])
    ghost = ctx.state["trail"].update(mask)
    behind = np.clip(ghost - mask, 0.0, 1.0)
    if behind.any():
        length = max(1, round(params["trail_blur_frac"] * ctx.rect.w))
        trail_alpha = motion_blur(behind, length) * params["trail_max_alpha"]
        out = alpha_over(out, _solid(out, ctx.assets.stats["trail_hex"]), trail_alpha)
    if mask.any():
        target = LabStats.from_dict(ctx.assets.stats["subject"])
        person = color_transfer(_window(ctx), target, params["transfer_strength"], mask)
        person = cv2.convertScaleAbs(person, alpha=params["darken"])
        alpha = inner_feather(mask, params["feather_frac"] * ctx.rect.w)
        out = alpha_over(out, person, alpha)
    return out


def night_blue(ctx: LookContext) -> np.ndarray:
    params = ctx.assets.spec.params
    gray = cv2.cvtColor(_window(ctx), cv2.COLOR_BGR2GRAY)
    brighter = cv2.convertScaleAbs(gray, alpha=params["brightness"])
    layer = duotone(brighter, params["dark_hex"], params["light_hex"])
    length = max(1, round(params["motion_blur_frac"] * ctx.rect.w))
    layer = motion_blur(layer, length)
    alpha = motion_blur(_window_mask(ctx), length)
    previous = ctx.state.get("night_lag")
    if previous is not None and previous[0].shape == layer.shape:
        lag = params["lag"]
        layer = cv2.addWeighted(layer, 1.0 - lag, previous[0], lag, 0.0)
        alpha = cv2.addWeighted(alpha, 1.0 - lag, previous[1], lag, 0.0)
    ctx.state["night_lag"] = (layer, alpha)
    out = alpha_over(ctx.state["plate"], layer, alpha)
    blur_sigma = params["blur_px"] * ctx.rect.w / ctx.assets.size[0]
    out = cv2.GaussianBlur(out, (0, 0), blur_sigma)
    return add_grain(out, params["grain_sigma"], _grain(ctx))


def mini_tv_warm(ctx: LookContext) -> np.ndarray:
    out = plate_only(ctx)
    photo_box = ctx.assets.spec.photo
    if photo_box is None:
        return out
    photo = Rect(0, 0, ctx.rect.w, ctx.rect.h).sub(photo_box)
    frame_h, frame_w = ctx.frame.shape[:2]
    crop = cover_fit(frame_w, frame_h, photo.w, photo.h)
    camera = ctx.frame[crop.y : crop.y1, crop.x : crop.x1]
    camera = cv2.resize(camera, (photo.w, photo.h), interpolation=cv2.INTER_AREA)
    target = LabStats.from_dict(ctx.assets.stats["photo"])
    strength = ctx.assets.spec.params["transfer_strength"]
    out[photo.y : photo.y1, photo.x : photo.x1] = color_transfer(camera, target, strength)
    return out


def blur_silhouette(ctx: LookContext) -> np.ndarray:
    params = ctx.assets.spec.params
    plate = plate_only(ctx)
    mask = _window_mask(ctx)
    if not mask.any():
        return plate
    alpha = np.clip(
        feather(mask, params["feather_frac"] * ctx.rect.w) * params["alpha_gain"], 0.0, 1.0
    )
    color_hex = ctx.assets.stats.get("silhouette_hex", params["silhouette_fallback"])
    out = alpha_over(plate, _solid(plate, color_hex), alpha)
    grain_area = (alpha > params["grain_min_alpha"]).astype(np.float32)
    return add_grain(out, params["grain_sigma"], _grain(ctx), grain_area)


def red_sidelight(ctx: LookContext) -> np.ndarray:
    params = ctx.assets.spec.params
    plate = plate_only(ctx)
    mask = _window_mask(ctx)
    if not mask.any():
        return plate
    low_pct, high_pct = params["stretch_percentiles"]
    levels = stretch_levels(_window(ctx), mask, low_pct, high_pct)
    light = head_side_light(
        mask, params["light_falloff_end"], params["light_min"], params["light_head_frac"]
    )
    lit = (levels * light[None, :]).astype(np.uint8)
    layer = duotone(lit, params["dark_hex"], params["light_hex"], params["gamma"])
    out = alpha_over(plate, layer, inner_feather(mask, params["feather_frac"] * ctx.rect.w))
    return add_grain(out, params["grain_sigma"], _grain(ctx))


def head_side_light(
    mask: np.ndarray, falloff_end: float, light_min: float, head_frac: float
) -> np.ndarray:
    person = mask > PERSON_THRESHOLD
    width = mask.shape[1]
    rows = np.flatnonzero(person.any(axis=1))
    if rows.size == 0:
        return np.ones(width, np.float32)
    head_end = rows[0] + max(1, round(head_frac * (rows[-1] + 1 - rows[0])))
    columns = np.flatnonzero(person[rows[0] : head_end].any(axis=0))
    left, right = columns[0], columns[-1] + 1
    progress = (np.arange(width, dtype=np.float32) - left) / max(1, right - left)
    edge = np.clip(progress / falloff_end, 0.0, 1.0)
    smooth = edge * edge * (3.0 - 2.0 * edge)
    return (1.0 - (1.0 - light_min) * smooth).astype(np.float32)


def sticker_face(ctx: LookContext) -> np.ndarray:
    params = ctx.assets.spec.params
    out = plate_only(ctx)
    mask = _window_mask(ctx)
    if mask.any():
        target = LabStats.from_dict(ctx.assets.stats["subject"])
        person = color_transfer(_window(ctx), target, params["transfer_strength"], mask)
        out = alpha_over(out, person, inner_feather(mask, params["feather_frac"] * ctx.rect.w))
    if ctx.face is not None and ctx.assets.stickers is not None:
        _paste_stickers(out, ctx, ctx.face)
    return out


def _paste_stickers(out: np.ndarray, ctx: LookContext, face: FaceLandmarks) -> None:
    assets = ctx.assets
    rect_origin = np.array([ctx.rect.x, ctx.rect.y], np.float32)
    if assets.sticker_parts is None:
        matrix = similarity_from_points(_cover_anchors(assets), face_anchor_points(face.points))
        if matrix is not None:
            matrix[:, 2] -= rect_origin
            paste_affine(out, assets.stickers, matrix)
        return
    if "sticker_src" not in ctx.state:
        ctx.state["sticker_src"] = warp_points(assets.face_points)
    dst = warp_points(face.points) - rect_origin
    matrix = similarity_from_points(ctx.state["sticker_src"], dst)
    if matrix is None:
        return
    linear = matrix[:, :2] * assets.spec.params["sticker_scale"]
    sprites = _sticker_sprites(ctx.state, assets.sticker_parts, linear)
    for part, (color, alpha, pivot) in zip(assets.sticker_parts, sprites, strict=True):
        x, y = np.round(part.weights @ dst[part.triangle] - pivot).astype(int)
        paste(out, color, int(x), int(y), alpha)


Sprite = tuple[np.ndarray, np.ndarray, np.ndarray]


def _sticker_sprites(
    state: dict[str, Any], parts: list[StickerPart], linear: np.ndarray
) -> list[Sprite]:
    cached = state.get("sticker_sprites")
    if cached is not None and _similar_enough(cached[0], linear):
        return cached[1]
    sprites = [warp_sprite(part.rgba, linear, part.center - part.origin) for part in parts]
    state["sticker_sprites"] = (linear.copy(), sprites)
    return sprites


def _similar_enough(before: np.ndarray, now: np.ndarray) -> bool:
    scale_before, scale_now = math.hypot(*before[:, 0]), math.hypot(*now[:, 0])
    turn = math.atan2(now[1, 0], now[0, 0]) - math.atan2(before[1, 0], before[0, 0])
    return (
        abs(scale_now / scale_before - 1.0) < STICKER_RESCALE_TOLERANCE
        and abs(math.remainder(turn, math.tau)) < STICKER_ROTATE_TOLERANCE
    )


def paper_collage(ctx: LookContext) -> np.ndarray:
    params = ctx.assets.spec.params
    out = plate_only(ctx)
    body = (_window_mask(ctx) > params["mask_threshold"]).astype(np.uint8)
    if body.any():
        if "paper" not in ctx.state:
            ctx.state["paper"] = _solid(out, params["paper_hex"])
        out = cv2.copyTo(ctx.state["paper"], _paper_mask(ctx, body).astype(np.uint8), out)
        cutout = _inset(body, params["body_inset_frac"] * ctx.frame.shape[1])
        person = contrast(_window(ctx), params["contrast"], cutout)
        person = add_color_noise(person, params["print_noise_sigma"], _grain(ctx))
        out = cv2.copyTo(person, cutout, out)
    if ctx.face is not None:
        _paste_face_elements(out, ctx, ctx.face)
    return out


def _inset(body: np.ndarray, radius_px: float) -> np.ndarray:
    # The camera mask runs a few pixels past the body, and a hard cut would show that wall rim.
    radius = max(1, round(radius_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(body, kernel)


def _paper_mask(ctx: LookContext, body: np.ndarray) -> np.ndarray:
    radius = max(1, round(ctx.assets.spec.params["paper_dilate_frac"] * ctx.rect.w))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    soft = cv2.GaussianBlur(cv2.dilate(body, kernel).astype(np.float32), (0, 0), radius)
    edge_band = 4.0 * soft * (1.0 - soft)
    return soft + _paper_jag(ctx) * edge_band > 0.5


def _paper_jag(ctx: LookContext) -> np.ndarray:
    shape = (ctx.rect.h, ctx.rect.w)
    jag = ctx.state.get("paper_jag")
    if jag is None or jag.shape != shape:
        noise = np.random.default_rng().standard_normal(shape, dtype=np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), PAPER_JAG_SIGMA)
        jag = noise * np.float32(PAPER_JAG_AMPLITUDE / max(float(noise.std()), 1e-6))
        ctx.state["paper_jag"] = jag
    return jag


def _paste_face_elements(out: np.ndarray, ctx: LookContext, face: FaceLandmarks) -> None:
    assets = ctx.assets
    if assets.face_points is None or not assets.elements:
        return
    matrix = similarity_from_points(_cover_anchors(assets), face_anchor_points(face.points))
    if matrix is None:
        return
    rect_origin = np.array([ctx.rect.x, ctx.rect.y], np.float64)
    for name, rgba in assets.elements.items():
        placed = matrix.copy()
        placed[:, 2] = matrix[:, :2] @ assets.stats["elements"][name] + matrix[:, 2] - rect_origin
        paste_affine(out, rgba, placed)


def _cover_anchors(assets: CoverAssets) -> np.ndarray:
    points = assets.face_points
    return points if len(points) == 3 else face_anchor_points(points)


def _window(ctx: LookContext) -> np.ndarray:
    rect = ctx.rect
    return ctx.frame[rect.y : rect.y1, rect.x : rect.x1]


def _window_mask(ctx: LookContext) -> np.ndarray:
    rect = ctx.rect
    if ctx.mask is None:
        return np.zeros((rect.h, rect.w), np.float32)
    return ctx.mask[rect.y : rect.y1, rect.x : rect.x1]


def _solid(like: np.ndarray, color_hex: str) -> np.ndarray:
    solid = np.empty_like(like)
    solid[:] = hex_to_bgr(color_hex)
    return solid


def _grain(ctx: LookContext) -> GrainTexture:
    if "grain" not in ctx.state:
        ctx.state["grain"] = GrainTexture(np.random.default_rng())
    return ctx.state["grain"]


LOOKS: dict[str, LookFn] = {
    "plate_only": plate_only,
    "passport_vintage": passport_vintage,
    "blur_silhouette": blur_silhouette,
    "sticker_face": sticker_face,
    "paper_collage": paper_collage,
    "ghost_profile": ghost_profile,
    "mini_tv_warm": mini_tv_warm,
    "night_blue": night_blue,
    "red_sidelight": red_sidelight,
}
