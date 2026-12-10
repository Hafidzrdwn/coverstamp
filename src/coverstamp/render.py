import cv2
import numpy as np

from coverstamp.fx.color import hex_to_bgr
from coverstamp.geometry import Rect


def box_thickness(frame_w: int) -> int:
    return max(2, round(frame_w / 640))


def draw_box(img: np.ndarray, rect: Rect, color_hex: str, thickness: int) -> None:
    cv2.rectangle(
        img, (rect.x, rect.y), (rect.x1, rect.y1), hex_to_bgr(color_hex), thickness, cv2.LINE_AA
    )


PLACEHOLDER_GREY = (90, 90, 90)
PLACEHOLDER_TEXT = (235, 235, 235)


def draw_placeholder(img: np.ndarray, rect: Rect, label: str) -> None:
    visible = rect.clip(img.shape[1], img.shape[0])
    if visible is None:
        return
    img[visible.y : visible.y1, visible.x : visible.x1] = PLACEHOLDER_GREY
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.6, min(visible.w, visible.h) / 120)
    thickness = max(1, round(scale * 2))
    (text_w, text_h), _ = cv2.getTextSize(label, font, scale, thickness)
    origin = (visible.x + (visible.w - text_w) // 2, visible.y + (visible.h + text_h) // 2)
    cv2.putText(img, label, origin, font, scale, PLACEHOLDER_TEXT, thickness, cv2.LINE_AA)
