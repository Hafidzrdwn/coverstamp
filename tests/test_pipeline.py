import threading

import numpy as np
import pytest

from coverstamp.tracking.pipeline import TrackingPipeline
from coverstamp.tracking.trackers import Tracked


class FakeTrackers:
    def __init__(self, gate: threading.Event | None = None, error: Exception | None = None) -> None:
        self.gate = gate
        self.error = error
        self.calls: list[tuple[float, bool, bool]] = []
        self.threads: set[int] = set()
        self.closed = False

    def track(self, frame: np.ndarray, t: float, need_seg: bool, need_face: bool) -> Tracked:
        if self.gate is not None:
            assert self.gate.wait(5)
        if self.error is not None:
            raise self.error
        self.calls.append((t, need_seg, need_face))
        self.threads.add(threading.get_ident())
        return Tracked([], None, None, {"t": t})

    def close(self) -> None:
        self.closed = True


def frame(value: int) -> np.ndarray:
    return np.full((4, 4, 3), value, np.uint8)


def test_without_pipeline_each_frame_comes_back_tracked_right_away() -> None:
    trackers = FakeTrackers()
    pipeline = TrackingPipeline(trackers, enabled=False)
    first = frame(1)

    pipeline.push(first, 0.5, True, False)
    ready = pipeline.pop()

    assert ready is not None
    assert ready.frame is first
    assert ready.t == 0.5
    assert ready.tracked.timings == {"t": 0.5}
    assert trackers.threads == {threading.get_ident()}


def test_pipeline_hands_back_the_previous_frame() -> None:
    pipeline = TrackingPipeline(FakeTrackers(), enabled=True)
    frames = [frame(i) for i in range(3)]

    pipeline.push(frames[0], 0.0, True, True)
    assert pipeline.pop() is None
    pipeline.push(frames[1], 0.1, True, True)
    second = pipeline.pop()
    pipeline.push(frames[2], 0.2, True, True)
    third = pipeline.pop()

    assert second is not None and third is not None
    assert (second.frame, second.t, second.tracked.timings) == (frames[0], 0.0, {"t": 0.0})
    assert (third.frame, third.t, third.tracked.timings) == (frames[1], 0.1, {"t": 0.1})
    pipeline.close()


def test_pipeline_tracks_the_new_frame_while_the_caller_works() -> None:
    gate = threading.Event()
    trackers = FakeTrackers(gate)
    pipeline = TrackingPipeline(trackers, enabled=True)

    pipeline.push(frame(0), 0.0, False, False)
    assert pipeline.pop() is None
    assert trackers.calls == []

    gate.set()
    pipeline.push(frame(1), 0.1, False, False)
    ready = pipeline.pop()

    assert ready is not None and ready.t == 0.0
    assert threading.get_ident() not in trackers.threads
    pipeline.close()


def test_each_frame_keeps_its_own_tracker_needs() -> None:
    trackers = FakeTrackers()
    pipeline = TrackingPipeline(trackers, enabled=True)

    pipeline.push(frame(0), 0.0, False, False)
    pipeline.push(frame(1), 0.1, True, False)
    pipeline.push(frame(2), 0.2, True, True)
    pipeline.close()

    assert trackers.calls == [(0.0, False, False), (0.1, True, False), (0.2, True, True)]


def test_close_waits_for_tracking_in_flight_before_closing_trackers() -> None:
    gate = threading.Event()
    trackers = FakeTrackers(gate)
    pipeline = TrackingPipeline(trackers, enabled=True)
    pipeline.push(frame(0), 0.0, True, True)
    threading.Timer(0.05, gate.set).start()

    pipeline.close()

    assert trackers.calls == [(0.0, True, True)]
    assert trackers.closed


def test_tracking_error_reaches_the_caller() -> None:
    pipeline = TrackingPipeline(FakeTrackers(error=RuntimeError("model rusak")), enabled=True)

    pipeline.push(frame(0), 0.0, True, True)
    pipeline.push(frame(1), 0.1, True, True)

    with pytest.raises(RuntimeError, match="model rusak"):
        pipeline.pop()
    pipeline.close()
