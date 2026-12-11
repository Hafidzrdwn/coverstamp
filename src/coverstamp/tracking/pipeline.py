from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from coverstamp.tracking.trackers import Tracked


class FrameTracker(Protocol):
    def track(self, frame: np.ndarray, t: float, need_seg: bool, need_face: bool) -> Tracked: ...

    def close(self) -> None: ...


@dataclass
class TrackedFrame:
    frame: np.ndarray
    t: float
    tracked: Tracked


class TrackingPipeline:
    def __init__(self, trackers: FrameTracker, enabled: bool) -> None:
        self._trackers = trackers
        # With the pipeline on, one frame is still being tracked while the previous one renders.
        self._in_flight = 1 if enabled else 0
        self._pending: deque[tuple[np.ndarray, float, Future[Tracked]]] = deque()
        self._pool = ThreadPoolExecutor(max_workers=1) if enabled else None

    def push(self, frame: np.ndarray, t: float, need_seg: bool, need_face: bool) -> None:
        if self._pool is None:
            future: Future[Tracked] = Future()
            future.set_result(self._trackers.track(frame, t, need_seg, need_face))
        else:
            future = self._pool.submit(self._trackers.track, frame, t, need_seg, need_face)
        self._pending.append((frame, t, future))

    def pop(self) -> TrackedFrame | None:
        if len(self._pending) <= self._in_flight:
            return None
        frame, t, future = self._pending.popleft()
        return TrackedFrame(frame, t, future.result())

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        self._trackers.close()
