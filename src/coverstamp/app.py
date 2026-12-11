import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import cv2

from coverstamp.camera import FRAME_SIZE, CameraError, open_source, read_frame
from coverstamp.config import AppConfig
from coverstamp.covers.assets import CACHE_DIR, AssetsMissingError, CoverAssets, load_assets
from coverstamp.covers.spec import COVERS
from coverstamp.geometry import Rect, center_rect
from coverstamp.gestures import Hand, PinchDetector, anchor_point, box_from_hands, pinch_ratio
from coverstamp.hud import FpsMeter, HudState, draw_hud
from coverstamp.recorder import Recorder, RecorderError, recording_path
from coverstamp.render import Renderer
from coverstamp.smoothing import BoxHold, BoxSmoother, PointsSmoother
from coverstamp.stack import CoverStack
from coverstamp.tracking.clock import MonotonicMs
from coverstamp.tracking.face import FACE_MODEL, FaceLandmarks, FaceTracker
from coverstamp.tracking.hands import HandTracker
from coverstamp.tracking.models import MODELS_DIR, ModelMissingError, require_model
from coverstamp.tracking.segmenter import SEG_MODEL_FILES, PersonSegmenter
from coverstamp.triggers import PinchTrigger, TimerTrigger, TriggerMode

WINDOW_NAME = "coverstamp"
KEY_ESC = 27
QUIT_KEYS = {ord("q"), ord("Q"), KEY_ESC}
FULLSCREEN_KEYS = {ord("f"), ord("F")}
HELP_KEYS = {ord("h"), ord("H")}
MODE_KEYS = {ord("m"), ord("M")}
RESET_KEYS = {ord("r"), ord("R")}
MANUAL_STAMP_KEYS = {ord("t"), ord("T")}
TIMINGS_KEYS = {ord("d"), ord("D")}
# Landmarks shake about half a pixel at rest; this calms the stickers without lagging a head turn.
FACE_MIN_CUTOFF = 1.5
FACE_BETA = 0.02
RECORD_KEY = ord(" ")
MANUAL_STAMP_FRAC = 0.6


class LiveSession:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.mode = TriggerMode(cfg.trigger.mode)
        self.recording = False
        self.stack = CoverStack(cfg.covers.order)
        self.box_smoother = BoxSmoother(
            cfg.box.one_euro_min_cutoff, cfg.box.one_euro_beta, cfg.box.lost_reset_s
        )
        self.box_hold = BoxHold(cfg.box.lost_reset_s)
        self.pinch_detector = PinchDetector(
            cfg.trigger.pinch_threshold, cfg.trigger.pinch_release, cfg.trigger.pinch_hold_s
        )
        self.timer = TimerTrigger(cfg.trigger.interval_s, cfg.trigger.first_delay_s)
        self.pinch_trigger = PinchTrigger(cfg.trigger.pinch_cooldown_s)
        self.fresh_box: Rect | None = None
        self.shown_box: Rect | None = None
        self.hands: list[Hand] = []

    def start(self, t: float) -> None:
        self.timer.start(t)

    def step(self, t: float, hands: Sequence[Hand], frame_w: int, frame_h: int) -> None:
        self.hands = list(hands)
        raw_box = box_from_hands(
            hands, frame_w, frame_h, self.cfg.box.min_size_frac, self.cfg.box.min_aspect
        )
        self.fresh_box = self.box_smoother.update(t, raw_box)
        self.shown_box = self.box_hold.update(t, self.fresh_box)
        pinched = self.pinch_detector.update(t, hands)
        if self.fresh_box is not None and self._should_stamp(t, pinched):
            self._stamp(self.fresh_box, t)

    def toggle_mode(self, t: float) -> None:
        if self.recording:
            return
        self.mode = TriggerMode.PINCH if self.mode is TriggerMode.TIMER else TriggerMode.TIMER
        self._restart_timer(t)

    def reset(self, t: float) -> None:
        self.stack.reset()
        self._restart_timer(t)

    def manual_stamp(self, t: float, frame_w: int, frame_h: int) -> None:
        rect = self.fresh_box or center_rect(frame_w, frame_h, MANUAL_STAMP_FRAC)
        self._stamp(rect, t)

    def hud_state(self, t: float) -> HudState:
        next_in = self.timer.time_to_next(t) if self.mode is TriggerMode.TIMER else None
        return HudState(
            recording=self.recording,
            mode=self.mode.value,
            interval_s=self.cfg.trigger.interval_s,
            next_in=next_in,
            pending=next_in == 0.0,
            done=self.stack.is_full,
            stamped=len(self.stack.items),
            total=len(self.stack.order),
            markers=[self._marker(hand) for hand in self.hands],
        )

    def _marker(self, hand: Hand) -> tuple[float, float, bool]:
        x, y = anchor_point(hand)
        return x, y, pinch_ratio(hand) < self.cfg.trigger.pinch_threshold

    def _should_stamp(self, t: float, pinched: bool) -> bool:
        if self.mode is TriggerMode.TIMER:
            return self.timer.should_stamp(t, box_valid=True)
        if self.pinch_trigger.should_stamp(t, pinched, box_valid=True):
            self.pinch_detector.consume()
            return True
        return False

    def _stamp(self, rect: Rect, t: float) -> None:
        self.stack.stamp(rect, t)
        if self.stack.is_full:
            self.timer.stop()

    def _restart_timer(self, t: float) -> None:
        if self.stack.is_full:
            self.timer.stop()
        else:
            self.timer.start(t)


def run_app(cfg: AppConfig, source: Path | None) -> int:
    try:
        return _run_loop(cfg, source)
    except (CameraError, ModelMissingError, AssetsMissingError, RecorderError) as error:
        print(error, file=sys.stderr)
        return 1


def _run_loop(cfg: AppConfig, source: Path | None) -> int:
    hand_model = require_model(MODELS_DIR, "hand_landmarker.task")
    seg_model = require_model(MODELS_DIR, SEG_MODEL_FILES[cfg.perf.seg_model])
    face_model = require_model(MODELS_DIR, FACE_MODEL)
    assets = load_assets(CACHE_DIR, {cover_id: COVERS[cover_id] for cover_id in cfg.covers.order})
    renderer = Renderer(assets, cfg)
    capture = open_source(cfg.camera, source)
    hand_tracker = HandTracker(hand_model)
    segmenter = PersonSegmenter(seg_model, "video")
    face_tracker = FaceTracker(face_model, "video")
    clock = MonotonicMs()
    seg_clock = MonotonicMs()
    face_clock = MonotonicMs()
    face_smoother = PointsSmoother(FACE_MIN_CUTOFF, FACE_BETA, cfg.box.lost_reset_s)
    face: FaceLandmarks | None = None
    face_frames = 0
    is_file = source is not None
    frame_interval = _file_frame_interval(capture) if is_file else 0.0
    session = LiveSession(cfg)
    fps_meter = FpsMeter()
    show_help = True
    show_timings = False
    fullscreen = False
    recorder: Recorder | None = None
    rec_start = 0.0
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, cfg.camera.width, cfg.camera.height)
    start = time.perf_counter()
    session.start(0.0)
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
            timings: dict[str, float] = {}
            stage_start = time.perf_counter()
            hands = hand_tracker.detect(frame, clock.next(t))
            session.step(t, hands, frame_w, frame_h)
            stage_start = _lap(timings, "hands", stage_start)

            mask = None
            if _needs_segmentation(session, assets):
                mask = segmenter.segment(frame, seg_clock.next(t))
            else:
                segmenter.reset()
            stage_start = _lap(timings, "seg", stage_start)

            if _needs_face(session, assets):
                if face_frames % cfg.perf.face_every == 0:
                    detected = face_tracker.detect(frame, face_clock.next(t))
                    raw = None if detected is None else detected.points
                    points = face_smoother.update(t, raw)
                    face = None if points is None else FaceLandmarks(points)
                face_frames += 1
            else:
                face, face_frames = None, 0
            stage_start = _lap(timings, "face", stage_start)

            output = renderer.render(frame, t, session.stack, mask, face, session.shown_box)
            _lap(timings, "render", stage_start)
            if recorder is not None:
                recorder.push(output, t)

            hud = session.hud_state(t)
            hud.rec_elapsed = t - rec_start
            hud.fps = fps_meter.tick(t)
            hud.show_help = show_help
            hud.timings = timings if show_timings else None
            preview = output.copy()
            draw_hud(preview, hud)
            cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(_wait_ms(frame_start, frame_interval)) & 0xFF
            if key in QUIT_KEYS or not _window_is_open():
                if recorder is not None:
                    _stop_recording(session, recorder)
                    recorder = None
                return 0
            if key == RECORD_KEY:
                if recorder is None:
                    recorder, rec_start = _start_recording(cfg, session, t), t
                else:
                    _stop_recording(session, recorder)
                    recorder = None
            elif key in FULLSCREEN_KEYS:
                fullscreen = not fullscreen
                _set_fullscreen(fullscreen)
            elif key in HELP_KEYS:
                show_help = not show_help
            elif key in TIMINGS_KEYS:
                show_timings = not show_timings
            elif key in MODE_KEYS:
                session.toggle_mode(t)
            elif key in RESET_KEYS:
                session.reset(t)
            elif key in MANUAL_STAMP_KEYS:
                session.manual_stamp(t, frame_w, frame_h)
    finally:
        if recorder is not None:
            _stop_recording_quietly(session, recorder)
        hand_tracker.close()
        segmenter.close()
        face_tracker.close()
        capture.release()
        cv2.destroyAllWindows()


def _start_recording(cfg: AppConfig, session: LiveSession, t: float) -> Recorder:
    session.recording = True
    session.reset(t)
    recorder = Recorder(
        recording_path(Path(cfg.output.dir), datetime.now()),
        size=FRAME_SIZE,
        fps=cfg.output.fps,
        crf=cfg.output.crf,
        preset=cfg.output.preset,
    )
    recorder.start(t)
    print(f"Merekam ke {recorder.path} ... (Spasi untuk berhenti)")
    return recorder


def _stop_recording(session: LiveSession, recorder: Recorder) -> None:
    session.recording = False
    path = recorder.stop()
    print(f"Rekaman disimpan: {path.resolve()}")


def _stop_recording_quietly(session: LiveSession, recorder: Recorder) -> None:
    try:
        _stop_recording(session, recorder)
    except RecorderError:
        # Only reached while another error is already propagating; that one is reported.
        pass


def _needs_segmentation(session: LiveSession, assets: dict[str, CoverAssets]) -> bool:
    return any(assets[cover.cover_id].spec.needs_segmentation for cover in session.stack.items)


def _needs_face(session: LiveSession, assets: dict[str, CoverAssets]) -> bool:
    return any(assets[cover.cover_id].spec.needs_face for cover in session.stack.items)


def _lap(timings: dict[str, float], stage: str, stage_start: float) -> float:
    now = time.perf_counter()
    timings[stage] = (now - stage_start) * 1000.0
    return now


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
