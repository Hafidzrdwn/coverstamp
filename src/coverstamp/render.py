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
