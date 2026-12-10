from dataclasses import dataclass, field

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 1
LINE_HEIGHT = 24
MARGIN = 12
PADDING = 10
SEGMENT_GAP = 22
PANEL_BRIGHTNESS = 0.35

WHITE = (235, 235, 235)
GREY = (150, 150, 150)
RED = (60, 60, 235)
AMBER = (40, 190, 255)
BLACK = (0, 0, 0)
MARKER_RADIUS = 9

HELP_LINES = (
    ("Spasi", "mulai/stop rekam"),
    ("M", "ganti timer/pinch"),
    ("R", "reset tumpukan"),
    ("T", "stamp manual"),
    ("F", "fullscreen"),
    ("H", "sembunyikan bantuan"),
    ("D", "waktu per tahap"),
    ("Q/Esc", "keluar"),
)


class FpsMeter:
    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.fps = 0.0
        self._last_t: float | None = None

    def tick(self, t: float) -> float:
        if self._last_t is not None and t > self._last_t:
            instant_fps = 1.0 / (t - self._last_t)
            if self.fps == 0.0:
                self.fps = instant_fps
            else:
                self.fps += self.alpha * (instant_fps - self.fps)
        if self._last_t is None or t > self._last_t:
            self._last_t = t
        return self.fps


@dataclass
class HudState:
    recording: bool = False
    rec_elapsed: float = 0.0
    mode: str = "timer"
    interval_s: float = 4.0
    next_in: float | None = None
    pending: bool = False
    done: bool = False
    stamped: int = 0
    total: int = 8
    fps: float = 0.0
    show_help: bool = True
    timings: dict[str, float] | None = None
    markers: list[tuple[float, float, bool]] = field(default_factory=list)


def draw_hud(img: np.ndarray, state: HudState) -> None:
    _draw_hand_markers(img, state.markers)
    _draw_status_line(img, state)
    if state.show_help:
        _draw_help(img)
    if state.timings:
        _draw_timings(img, state.timings)


def _draw_status_line(img: np.ndarray, state: HudState) -> None:
    segments = _status_segments(state)
    widths = [_text_width(text) for text, _ in segments]
    dot_radius = 6
    rec_indent = 2 * dot_radius + 8 if state.recording else 0
    content_width = rec_indent + sum(widths) + SEGMENT_GAP * (len(segments) - 1)
    x0, y0 = MARGIN, MARGIN
    _darken(img, x0, y0, x0 + content_width + 2 * PADDING, y0 + LINE_HEIGHT + 2 * PADDING)

    baseline_y = y0 + PADDING + LINE_HEIGHT - 7
    x = x0 + PADDING
    if state.recording:
        cv2.circle(img, (x + dot_radius, baseline_y - 6), dot_radius, RED, -1, cv2.LINE_AA)
        x += rec_indent
    for index, ((text, color), width) in enumerate(zip(segments, widths, strict=True)):
        if index > 0:
            cv2.circle(img, (x - SEGMENT_GAP // 2, baseline_y - 6), 2, GREY, -1, cv2.LINE_AA)
        _put_text(img, text, (x, baseline_y), color)
        x += width + SEGMENT_GAP


def _draw_hand_markers(img: np.ndarray, markers: list[tuple[float, float, bool]]) -> None:
    for x, y, pinching in markers:
        center = (round(x), round(y))
        cv2.circle(img, center, MARKER_RADIUS + 2, BLACK, 2, cv2.LINE_AA)
        if pinching:
            cv2.circle(img, center, MARKER_RADIUS, AMBER, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, center, MARKER_RADIUS, WHITE, 2, cv2.LINE_AA)


def _status_segments(state: HudState) -> list[tuple[str, tuple[int, int, int]]]:
    segments = []
    if state.recording:
        segments.append((f"REC {_format_clock(state.rec_elapsed)}", RED))
    if state.mode == "timer":
        segments.append((f"TIMER {state.interval_s:.1f}s", WHITE))
    else:
        segments.append(("PINCH", WHITE))
    if state.done:
        segments.append(("done", GREY))
    elif state.pending:
        segments.append(("pending", AMBER))
    elif state.next_in is not None:
        segments.append((f"next {max(0.0, state.next_in):.1f}s", WHITE))
    segments.append((f"{state.stamped}/{state.total}", WHITE))
    segments.append((f"{state.fps:.0f} fps", GREY))
    return segments


def _draw_help(img: np.ndarray) -> None:
    key_column = max(_text_width(key) for key, _ in HELP_LINES) + 14
    content_width = key_column + max(_text_width(action) for _, action in HELP_LINES)
    content_height = LINE_HEIGHT * len(HELP_LINES)
    x0 = MARGIN
    y1 = img.shape[0] - MARGIN
    y0 = y1 - content_height - 2 * PADDING
    _darken(img, x0, y0, x0 + content_width + 2 * PADDING, y1)
    for row, (key, action) in enumerate(HELP_LINES):
        baseline_y = y0 + PADDING + LINE_HEIGHT * (row + 1) - 7
        _put_text(img, key, (x0 + PADDING, baseline_y), AMBER)
        _put_text(img, action, (x0 + PADDING + key_column, baseline_y), WHITE)


def _draw_timings(img: np.ndarray, timings: dict[str, float]) -> None:
    lines = [f"{stage} {ms:5.1f} ms" for stage, ms in timings.items()]
    content_width = max(_text_width(line) for line in lines)
    x1 = img.shape[1] - MARGIN
    x0 = x1 - content_width - 2 * PADDING
    y0 = MARGIN
    _darken(img, x0, y0, x1, y0 + LINE_HEIGHT * len(lines) + 2 * PADDING)
    for row, line in enumerate(lines):
        baseline_y = y0 + PADDING + LINE_HEIGHT * (row + 1) - 7
        _put_text(img, line, (x1 - PADDING - _text_width(line), baseline_y), WHITE)


def _format_clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def _darken(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    height, width = img.shape[:2]
    x0, x1 = max(0, x0), min(width, x1)
    y0, y1 = max(0, y0), min(height, y1)
    if x1 <= x0 or y1 <= y0:
        return
    img[y0:y1, x0:x1] = cv2.convertScaleAbs(img[y0:y1, x0:x1], alpha=PANEL_BRIGHTNESS)


def _text_width(text: str) -> int:
    (width, _), _ = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
    return width


def _put_text(img: np.ndarray, text: str, origin: tuple[int, int], color: tuple) -> None:
    cv2.putText(img, text, origin, FONT, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)
