from pathlib import Path

import cv2
import numpy as np
import pytest

from coverstamp.camera import CameraError, open_source, read_frame
from coverstamp.config import CameraConfig


class FakeCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = frames
        self.position = 0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.position >= len(self.frames):
            return False, None
        frame = self.frames[self.position]
        self.position += 1
        return True, frame.copy()

    def set(self, prop: int, value: float) -> bool:
        self.position = int(value)
        return True


def left_white_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    frame = np.zeros((height, width, 3), np.uint8)
    frame[:, : width // 2] = 255
    return frame


def test_read_frame_mirrors_horizontally() -> None:
    frame = read_frame(FakeCapture([left_white_frame()]), mirror=True, loop=False)

    assert frame is not None
    assert frame[0, 0, 0] == 0
    assert frame[0, -1, 0] == 255


def test_read_frame_without_mirror_keeps_orientation() -> None:
    frame = read_frame(FakeCapture([left_white_frame()]), mirror=False, loop=False)

    assert frame is not None
    assert frame[0, 0, 0] == 255


def test_read_frame_resizes_to_720p() -> None:
    capture = FakeCapture([left_white_frame(640, 480)])

    frame = read_frame(capture, mirror=False, loop=False)

    assert frame is not None
    assert frame.shape == (720, 1280, 3)


def test_read_frame_loops_back_to_start() -> None:
    first = np.full((720, 1280, 3), 10, np.uint8)
    second = np.full((720, 1280, 3), 20, np.uint8)
    capture = FakeCapture([first, second])

    values = [read_frame(capture, mirror=False, loop=True)[0, 0, 0] for _ in range(3)]

    assert values == [10, 20, 10]


def test_read_frame_returns_none_at_end_without_loop() -> None:
    capture = FakeCapture([left_white_frame()])
    read_frame(capture, mirror=False, loop=False)

    assert read_frame(capture, mirror=False, loop=False) is None


def test_open_source_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(CameraError, match="tidak ditemukan"):
        open_source(CameraConfig(), tmp_path / "nope.mp4")


class RecordingWebcam:
    def __init__(self, index: int, backend: int) -> None:
        self.backend = backend
        self.props: list[int] = []

    def isOpened(self) -> bool:
        return True

    def set(self, prop: int, value: float) -> bool:
        self.props.append(prop)
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        return True, np.zeros((720, 1280, 3), np.uint8)

    def release(self) -> None:
        pass


def test_webcam_requests_mjpg_after_size_and_fps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", RecordingWebcam)

    capture = open_source(CameraConfig(), None)

    assert capture.props[-1] == cv2.CAP_PROP_FOURCC
    assert {cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS} <= set(
        capture.props[:-1]
    )


def test_webcam_tries_dshow_then_msmf_and_explains_the_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tried: list[int] = []

    class ClosedWebcam(RecordingWebcam):
        def isOpened(self) -> bool:
            tried.append(self.backend)
            return False

    monkeypatch.setattr(cv2, "VideoCapture", ClosedWebcam)

    with pytest.raises(CameraError, match="izin kamera") as error:
        open_source(CameraConfig(index=2), None)

    assert tried == [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    assert "index 2" in str(error.value)
    assert "tutup aplikasi lain" in str(error.value)


def test_webcam_held_by_another_app_on_dshow_falls_back_to_msmf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BusyOnDshow(RecordingWebcam):
        def read(self) -> tuple[bool, np.ndarray | None]:
            if self.backend == cv2.CAP_DSHOW:
                return False, None
            return super().read()

    monkeypatch.setattr(cv2, "VideoCapture", BusyOnDshow)

    capture = open_source(CameraConfig(), None)

    assert capture.backend == cv2.CAP_MSMF
