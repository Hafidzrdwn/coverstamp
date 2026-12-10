from typing import Any

import cv2
import numpy as np

from coverstamp.config import AppConfig
from coverstamp.covers.assets import CoverAssets
from coverstamp.covers.looks import LOOKS, LookContext
from coverstamp.fx.color import hex_to_bgr
from coverstamp.fx.compose import paste
from coverstamp.geometry import Rect, overlay_rect, pad_box
from coverstamp.stack import CoverStack, StampedCover
from coverstamp.tracking.face import FaceLandmarks

Overlay = tuple[np.ndarray, Rect, np.ndarray | None]


def box_thickness(frame_w: int) -> int:
    return max(2, round(frame_w / 640))


def draw_box(img: np.ndarray, rect: Rect, color_hex: str, thickness: int) -> None:
    cv2.rectangle(
        img, (rect.x, rect.y), (rect.x1, rect.y1), hex_to_bgr(color_hex), thickness, cv2.LINE_AA
    )


def cover_state(assets: CoverAssets, rect: Rect) -> dict[str, Any]:
    plate = cv2.resize(assets.plate, (rect.w, rect.h), interpolation=cv2.INTER_AREA)
    overlays = []
    for region in assets.spec.keep:
        place = overlay_rect(pad_box(region.box), assets.size, (rect.w, rect.h))
        if place.w < 1 or place.h < 1:
            continue
        image = cv2.resize(
            assets.overlays[region.name], (place.w, place.h), interpolation=cv2.INTER_AREA
        )
        overlays.append(_split_alpha(image, place))
    return {"plate": plate, "overlays": overlays}


class Renderer:
    def __init__(self, assets: dict[str, CoverAssets], cfg: AppConfig) -> None:
        self.assets = assets
        self.box_color = cfg.box.color

    def render(
        self,
        frame: np.ndarray,
        t: float,
        stack: CoverStack,
        mask: np.ndarray | None,
        face: FaceLandmarks | None,
        box: Rect | None,
    ) -> np.ndarray:
        output = frame.copy()
        for cover in stack.items:
            content = self._cover_content(cover, frame, t, mask, face)
            paste(output, content, cover.rect.x, cover.rect.y)
        if box is not None:
            draw_box(output, box, self.box_color, box_thickness(output.shape[1]))
        return output

    def _cover_content(
        self,
        cover: StampedCover,
        frame: np.ndarray,
        t: float,
        mask: np.ndarray | None,
        face: FaceLandmarks | None,
    ) -> np.ndarray:
        assets = self.assets[cover.cover_id]
        if not cover.state:
            cover.state.update(cover_state(assets, cover.rect))
        ctx = LookContext(frame, mask, face, cover.rect, assets, cover.state, t)
        content = LOOKS[assets.spec.look](ctx)
        for image, place, alpha in cover.state["overlays"]:
            paste(content, image, place.x, place.y, alpha)
        return content


def _split_alpha(image: np.ndarray, place: Rect) -> Overlay:
    if image.ndim == 3 and image.shape[2] == 4:
        return image[..., :3].copy(), place, image[..., 3].astype(np.float32) / 255.0
    return image, place, None
