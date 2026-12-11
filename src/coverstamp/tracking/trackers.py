import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from coverstamp.config import PerfConfig
from coverstamp.fx.mask import solid_person
from coverstamp.gestures import Hand
from coverstamp.smoothing import PointsSmoother
from coverstamp.tracking.clock import MonotonicMs
from coverstamp.tracking.face import FaceLandmarks

# Landmarks shake about half a pixel at rest; this calms the stickers without lagging a head turn.
FACE_MIN_CUTOFF = 1.5
FACE_BETA = 0.02
STAGES = ("hands", "seg", "face")


@dataclass
class Tracked:
    hands: list[Hand]
    mask: np.ndarray | None
    face: FaceLandmarks | None
    timings: dict[str, float]


class Trackers:
    def __init__(
        self,
        hand_tracker: Any,
        segmenter: Any,
        face_tracker: Any,
        perf: PerfConfig,
        lost_reset_s: float,
        parallel: bool = True,
    ) -> None:
        self.hand_tracker = hand_tracker
        self.segmenter = segmenter
        self.face_tracker = face_tracker
        self.perf = perf
        self._clocks = {stage: MonotonicMs() for stage in STAGES}
        self._face_smoother = PointsSmoother(FACE_MIN_CUTOFF, FACE_BETA, lost_reset_s)
        self._face: FaceLandmarks | None = None
        self._face_frames = 0
        # MediaPipe releases the GIL while it infers, so the three trackers overlap on threads.
        self._pool = ThreadPoolExecutor(max_workers=len(STAGES)) if parallel else None

    def track(self, frame: np.ndarray, t: float, need_seg: bool, need_face: bool) -> Tracked:
        jobs: dict[str, Callable[[], Any]] = {"hands": lambda: self._hands(frame, t)}
        if need_seg:
            jobs["seg"] = lambda: self._mask(frame, t)
        else:
            self.segmenter.reset()
        if need_face:
            if self._face_frames % self.perf.face_every == 0:
                jobs["face"] = lambda: self._detect_face(frame, t)
            self._face_frames += 1
        else:
            self._face, self._face_frames = None, 0
        results, timings = self._run(jobs)
        if "face" in results:
            self._face = results["face"]
        return Tracked(results["hands"], results.get("seg"), self._face, timings)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        self.hand_tracker.close()
        self.segmenter.close()
        self.face_tracker.close()

    def _run(self, jobs: dict[str, Callable[[], Any]]) -> tuple[dict[str, Any], dict[str, float]]:
        if self._pool is None:
            outcomes = {stage: _timed(job) for stage, job in jobs.items()}
        else:
            futures = {stage: self._pool.submit(_timed, job) for stage, job in jobs.items()}
            outcomes = {stage: future.result() for stage, future in futures.items()}
        results = {stage: result for stage, (result, _) in outcomes.items()}
        timings = {stage: outcomes[stage][1] if stage in outcomes else 0.0 for stage in STAGES}
        return results, timings

    def _hands(self, frame: np.ndarray, t: float) -> list[Hand]:
        scale = self.perf.hand_scale
        hands = self.hand_tracker.detect(_shrink(frame, scale), self._clocks["hands"].next(t))
        if scale == 1:
            return hands
        return [
            Hand(landmarks=hand.landmarks / np.float32(scale), score=hand.score) for hand in hands
        ]

    def _mask(self, frame: np.ndarray, t: float) -> np.ndarray:
        scale = self.perf.seg_scale
        mask = self.segmenter.segment(_shrink(frame, scale), self._clocks["seg"].next(t))
        mask = solid_person(mask)
        if scale == 1:
            return mask
        return cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)

    def _detect_face(self, frame: np.ndarray, t: float) -> FaceLandmarks | None:
        detected = self.face_tracker.detect(frame, self._clocks["face"].next(t))
        points = self._face_smoother.update(t, None if detected is None else detected.points)
        return None if points is None else FaceLandmarks(points)


def _shrink(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _timed(job: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    result = job()
    return result, (time.perf_counter() - start) * 1000.0
