import sys
import time
from pathlib import Path

import cv2

from coverstamp.camera import CameraError, open_source, read_frame
from coverstamp.config import AppConfig
from coverstamp.gestures import box_from_hands
from coverstamp.hud import FpsMeter, HudState, draw_hud
from coverstamp.render import box_thickness, draw_box
from coverstamp.smoothing import BoxHold, BoxSmoother
from coverstamp.tracking.clock import MonotonicMs
from coverstamp.tracking.hands import HandTracker
from coverstamp.tracking.models import MODELS_DIR, ModelMissingError, require_model

WINDOW_NAME = "coverstamp"
KEY_ESC = 27
QUIT_KEYS = {ord("q"), ord("Q"), KEY_ESC}
FULLSCREEN_KEYS = {ord("f"), ord("F")}
HELP_KEYS = {ord("h"), ord("H")}


def run_app(cfg: AppConfig, source: Path | None) -> int:
    try:
        return _run_loop(cfg, source)
    except (CameraError, ModelMissingError) as error:
        print(error, file=sys.stderr)
        return 1


def _run_loop(cfg: AppConfig, source: Path | None) -> int:
    hand_model = require_model(MODELS_DIR, "hand_landmarker.task")
    capture = open_source(cfg.camera, source)
    hand_tracker = HandTracker(hand_model)
    box_smoother = BoxSmoother(
        cfg.box.one_euro_min_cutoff, cfg.box.one_euro_beta, cfg.box.lost_reset_s
    )
    box_hold = BoxHold(cfg.box.lost_reset_s)
    clock = MonotonicMs()
    is_file = source is not None
    frame_interval = _file_frame_interval(capture) if is_file else 0.0
    hud = HudState(
        mode=cfg.trigger.mode,
        interval_s=cfg.trigger.interval_s,
        total=len(cfg.covers.order),
    )
    fps_meter = FpsMeter()
    fullscreen = False
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, cfg.camera.width, cfg.camera.height)
    start = time.perf_counter()
    try:
        while True:
            frame_start = time.perf_counter()
            frame = read_frame(capture, mirror=cfg.camera.mirror, loop=is_file)
            if frame is None:
                print(
                    "Kamera berhenti mengirim gambar. Cabut-pasang kamera atau tutup aplikasi "
                    "lain yang memakainya, lalu jalankan lagi.",
                    file=sys.stderr,
                )
                return 1

            t = frame_start - start
            frame_h, frame_w = frame.shape[:2]
            hands = hand_tracker.detect(frame, clock.next(t))
            raw_box = box_from_hands(
                hands, frame_w, frame_h, cfg.box.min_size_frac, cfg.box.min_aspect
            )
            box = box_smoother.update(t, raw_box)
            shown_box = box_hold.update(t, box)

            output = frame
            if shown_box is not None:
                draw_box(output, shown_box, cfg.box.color, box_thickness(frame_w))

            hud.fps = fps_meter.tick(t)
            preview = output.copy()
            draw_hud(preview, hud)
            cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(_wait_ms(frame_start, frame_interval)) & 0xFF
            if key in QUIT_KEYS or not _window_is_open():
                return 0
            if key in FULLSCREEN_KEYS:
                fullscreen = not fullscreen
                _set_fullscreen(fullscreen)
            elif key in HELP_KEYS:
                hud.show_help = not hud.show_help
    finally:
        hand_tracker.close()
        capture.release()
        cv2.destroyAllWindows()


def _file_frame_interval(capture: cv2.VideoCapture) -> float:
    fps = capture.get(cv2.CAP_PROP_FPS)
    return 1.0 / fps if fps > 0 else 0.0


def _wait_ms(frame_start: float, frame_interval: float) -> int:
    remaining_s = frame_interval - (time.perf_counter() - frame_start)
    return max(1, int(remaining_s * 1000))


def _window_is_open() -> bool:
    return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1


def _set_fullscreen(enabled: bool) -> None:
    mode = cv2.WINDOW_FULLSCREEN if enabled else cv2.WINDOW_NORMAL
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)
