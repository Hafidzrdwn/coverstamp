import numpy as np
import pytest

from coverstamp.config import PerfConfig
from coverstamp.gestures import Hand
from coverstamp.tracking.face import FaceLandmarks
from coverstamp.tracking.trackers import Trackers

FRAME = np.zeros((720, 1280, 3), np.uint8)


class FakeHandTracker:
    def __init__(self) -> None:
        self.sizes: list[tuple[int, int]] = []

    def detect(self, frame: np.ndarray, ts_ms: int) -> list[Hand]:
        height, width = frame.shape[:2]
        self.sizes.append((width, height))
        return [Hand(landmarks=np.array([[width / 2, height / 4]], np.float32), score=0.9)]

    def close(self) -> None:
        pass


class FakeSegmenter:
    def __init__(self) -> None:
        self.sizes: list[tuple[int, int]] = []
        self.resets = 0

    def segment(self, frame: np.ndarray, ts_ms: int | None = None) -> np.ndarray:
        height, width = frame.shape[:2]
        self.sizes.append((width, height))
        return np.ones((height, width), np.float32)

    def reset(self) -> None:
        self.resets += 1

    def close(self) -> None:
        pass


class FakeFaceTracker:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame: np.ndarray, ts_ms: int | None = None) -> FaceLandmarks:
        self.calls += 1
        height, width = frame.shape[:2]
        return FaceLandmarks(np.full((478, 2), (width / 2, height / 2), np.float32))

    def close(self) -> None:
        pass


def make_trackers(parallel: bool = True, **perf: float) -> Trackers:
    settings = {"face_every": 1, "hand_scale": 0.5, "seg_scale": 0.5} | perf
    return Trackers(
        FakeHandTracker(),
        FakeSegmenter(),
        FakeFaceTracker(),
        PerfConfig(**settings),
        lost_reset_s=0.3,
        parallel=parallel,
    )


def test_hands_are_tracked_small_but_reported_in_frame_pixels() -> None:
    trackers = make_trackers()

    tracked = trackers.track(FRAME, 0.0, need_seg=False, need_face=False)

    assert trackers.hand_tracker.sizes == [(640, 360)]
    assert np.allclose(tracked.hands[0].landmarks, [[640.0, 180.0]])


def test_full_scale_hands_use_the_frame_as_is() -> None:
    trackers = make_trackers(hand_scale=1.0)

    trackers.track(FRAME, 0.0, need_seg=False, need_face=False)

    assert trackers.hand_tracker.sizes == [(1280, 720)]


def test_mask_is_segmented_small_but_returned_at_frame_size() -> None:
    trackers = make_trackers()

    tracked = trackers.track(FRAME, 0.0, need_seg=True, need_face=False)

    assert trackers.segmenter.sizes == [(640, 360)]
    assert tracked.mask is not None
    assert tracked.mask.shape == (720, 1280)


class PersonAndFanSegmenter(FakeSegmenter):
    def segment(self, frame: np.ndarray, ts_ms: int | None = None) -> np.ndarray:
        height, width = frame.shape[:2]
        mask = np.zeros((height, width), np.float32)
        mask[height // 2 :, width // 3 : 2 * width // 3] = 1.0
        mask[: height // 8, : width // 8] = 1.0
        return mask


def test_mask_keeps_only_the_person() -> None:
    trackers = make_trackers()
    trackers.segmenter = PersonAndFanSegmenter()

    tracked = trackers.track(FRAME, 0.0, need_seg=True, need_face=False)

    assert tracked.mask is not None
    assert not tracked.mask[:80, :140].any()
    assert tracked.mask[400:, 450:830].all()


def test_segmentation_is_skipped_and_reset_when_not_needed() -> None:
    trackers = make_trackers()

    tracked = trackers.track(FRAME, 0.0, need_seg=False, need_face=False)

    assert tracked.mask is None
    assert trackers.segmenter.sizes == []
    assert trackers.segmenter.resets == 1


def test_face_runs_every_n_frames_and_holds_in_between() -> None:
    trackers = make_trackers(face_every=2)

    faces = [trackers.track(FRAME, i / 30, need_seg=False, need_face=True).face for i in range(4)]

    assert trackers.face_tracker.calls == 2
    assert all(face is not None for face in faces)
    assert faces[1] is faces[0]
    assert np.allclose(faces[0].points, (640.0, 360.0))


def test_face_is_dropped_when_no_cover_needs_it() -> None:
    trackers = make_trackers()
    trackers.track(FRAME, 0.0, need_seg=False, need_face=True)

    assert trackers.track(FRAME, 1 / 30, need_seg=False, need_face=False).face is None


def test_timings_always_list_every_tracker() -> None:
    tracked = make_trackers().track(FRAME, 0.0, need_seg=False, need_face=False)

    assert list(tracked.timings) == ["hands", "seg", "face"]
    assert tracked.timings["seg"] == tracked.timings["face"] == 0.0


@pytest.mark.parametrize("parallel", [True, False])
def test_parallel_and_sequential_tracking_agree(parallel: bool) -> None:
    tracked = make_trackers(parallel=parallel).track(FRAME, 0.0, need_seg=True, need_face=True)

    assert np.allclose(tracked.hands[0].landmarks, [[640.0, 180.0]])
    assert tracked.mask is not None and tracked.mask.shape == (720, 1280)
    assert tracked.face is not None
