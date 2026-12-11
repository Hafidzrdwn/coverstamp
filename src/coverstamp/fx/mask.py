import cv2
import numpy as np

PERSON_THRESHOLD = 0.5
# An extra part at the bottom edge (an arm split off by the frame) is at least this share of the
# largest part; anything smaller there is noise.
BODY_PART_MIN = 0.05
# Holes up to this share of the frame are mask noise; bigger ones are real gaps, e.g. arm and body.
HOLE_MAX = 0.004
# The soft edge of the mask is kept this far around the person, as a share of the frame width.
EDGE_FRAC = 0.01


def solid_person(mask: np.ndarray) -> np.ndarray:
    binary = (mask > PERSON_THRESHOLD).astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(mask.shape, np.float32)
    parents = hierarchy[0][:, 3]
    kept = _person_parts(contours, parents, mask.shape[0])
    body = np.zeros_like(binary)
    cv2.drawContours(body, [contours[i] for i in kept], -1, 1, cv2.FILLED)
    hole_max = HOLE_MAX * mask.size
    gaps = [
        contour
        for contour, parent in zip(contours, parents, strict=True)
        if parent in kept and cv2.contourArea(contour) > hole_max
    ]
    cv2.drawContours(body, gaps, -1, 0, cv2.FILLED)
    side = 2 * max(1, round(EDGE_FRAC * mask.shape[1])) + 1
    zone = cv2.dilate(body, np.ones((side, side), np.uint8))
    solid = cv2.copyTo(mask.astype(np.float32), zone, np.zeros(mask.shape, np.float32))
    solid[body > binary] = 1.0
    return solid


def _person_parts(contours: tuple, parents: np.ndarray, height: int) -> set[int]:
    outer = [i for i, parent in enumerate(parents) if parent < 0]
    areas = {i: cv2.contourArea(contours[i]) for i in outer}
    largest = max(outer, key=lambda i: areas[i])
    kept = {largest}
    for i in outer:
        _, top, _, rows = cv2.boundingRect(contours[i])
        if top + rows >= height and areas[i] >= BODY_PART_MIN * areas[largest]:
            kept.add(i)
    return kept
