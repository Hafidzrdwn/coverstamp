from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from coverstamp.recorder import Recorder, recording_path, slots_to_write


def test_first_push_writes_one_frame() -> None:
    assert slots_to_write(0, 0.0, 30, 0) == 1


def test_late_push_fills_missing_slots() -> None:
    assert slots_to_write(0, 0.1, 30, 1) == 3


def test_push_ahead_of_schedule_writes_nothing() -> None:
    assert slots_to_write(0, 0.1, 30, 4) == 0


def test_one_second_has_thirty_one_slots() -> None:
    assert slots_to_write(0, 1.0, 30, 0) == 31


def test_float_rounding_does_not_drop_a_slot() -> None:
    assert slots_to_write(0, 0.7, 30, 0) == 22


def test_recording_path_uses_timestamp(tmp_path: Path) -> None:
    path = recording_path(tmp_path, datetime(2026, 12, 10, 9, 5, 7))

    assert path == tmp_path / "coverstamp_20261210_090507.mp4"


def count_frames(path: Path) -> tuple[int, tuple[int, int]]:
    capture = cv2.VideoCapture(str(path))
    count, size = 0, (0, 0)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        count += 1
        size = (frame.shape[1], frame.shape[0])
    capture.release()
    return count, size


def test_recorder_writes_cfr_file(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path / "out" / "take.mp4", size=(1280, 720), fps=30)
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, :640] = (20, 255, 57)

    recorder.start(0.0)
    for t in (0.0, 0.1, 0.2, 0.5):
        recorder.push(frame, t)
    path = recorder.stop()

    assert path == tmp_path / "out" / "take.mp4"
    assert count_frames(path) == (16, (1280, 720))
