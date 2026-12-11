from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from coverstamp.config import CameraConfig

FRAME_SIZE = (1280, 720)
WEBCAM_BACKENDS = (cv2.CAP_DSHOW, cv2.CAP_MSMF)


class CameraError(Exception):
    pass


class FrameSource(Protocol):
    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def set(self, prop: int, value: float) -> bool: ...


def open_source(cfg: CameraConfig, source: Path | None) -> cv2.VideoCapture:
    if source is not None:
        return _open_video_file(source)
    for backend in WEBCAM_BACKENDS:
        capture = _open_webcam(cfg, backend)
        if capture is not None:
            return capture
    raise CameraError(
        f"Kamera index {cfg.index} tidak bisa dibuka. Cek index kamera di config.toml, "
        "cek izin kamera Windows (Settings → Privacy & security → Camera → izinkan desktop "
        "apps), dan tutup aplikasi lain yang memakai kamera."
    )


def read_frame(cap: FrameSource, mirror: bool, loop: bool) -> np.ndarray | None:
    ok, frame = cap.read()
    if not ok and loop:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    if not ok or frame is None:
        return None
    if (frame.shape[1], frame.shape[0]) != FRAME_SIZE:
        frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    if mirror:
        frame = cv2.flip(frame, 1)
    return frame


def _open_video_file(source: Path) -> cv2.VideoCapture:
    if not source.is_file():
        raise CameraError(f"File video '{source}' tidak ditemukan. Cek path di --source.")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise CameraError(f"File video '{source}' tidak bisa dibuka. Coba file mp4 lain.")
    return capture


def _open_webcam(cfg: CameraConfig, backend: int) -> cv2.VideoCapture | None:
    capture = cv2.VideoCapture(cfg.index, backend)
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    capture.set(cv2.CAP_PROP_FPS, cfg.fps)
    # DSHOW falls back to raw YUY2 when size or fps is set after the FOURCC, and raw 720p
    # only fits ~10 fps through USB 2.0. MJPG must be requested last to get 30 fps.
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    # DSHOW can report "opened" while another app holds the camera; only a real read proves it.
    ok, _ = capture.read()
    if not ok:
        capture.release()
        return None
    return capture
