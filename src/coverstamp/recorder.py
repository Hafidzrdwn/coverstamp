import math
import queue
import threading
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg
import numpy as np

QUEUE_SIZE = 90
_STOP = None


class RecorderError(Exception):
    pass


def slots_to_write(t0: float, t: float, fps: float, written: int) -> int:
    return max(0, math.floor((t - t0) * fps + 1e-9) + 1 - written)


def recording_path(output_dir: Path, now: datetime) -> Path:
    return output_dir / f"coverstamp_{now:%Y%m%d_%H%M%S}.mp4"


class Recorder:
    def __init__(
        self,
        path: Path,
        size: tuple[int, int] = (1280, 720),
        fps: int = 30,
        crf: int = 18,
        preset: str = "veryfast",
    ) -> None:
        self.path = path
        self.size = size
        self.fps = fps
        self.crf = crf
        self.preset = preset
        self._frames: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=QUEUE_SIZE)
        self._worker: threading.Thread | None = None
        self._error: Exception | None = None
        self._t0 = 0.0
        self._written = 0

    def start(self, t0: float) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = t0
        self._written = 0
        self._worker = threading.Thread(target=self._write_loop, daemon=True)
        self._worker.start()

    def push(self, frame: np.ndarray, t: float) -> None:
        self._raise_if_failed()
        for _ in range(slots_to_write(self._t0, t, self.fps, self._written)):
            self._frames.put(frame)
            self._written += 1

    def stop(self) -> Path:
        if self._worker is not None:
            self._frames.put(_STOP)
            self._worker.join()
            self._worker = None
        self._raise_if_failed()
        return self.path

    def _write_loop(self) -> None:
        writer = imageio_ffmpeg.write_frames(
            str(self.path),
            self.size,
            fps=self.fps,
            codec="libx264",
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            quality=None,
            output_params=["-crf", str(self.crf), "-preset", self.preset],
        )
        try:
            writer.send(None)
            while (frame := self._frames.get()) is not _STOP:
                writer.send(np.ascontiguousarray(frame))
        except Exception as error:
            # Re-raised on the main thread by push/stop, where the user can see it.
            self._error = error
            self._drain_queue()
        finally:
            writer.close()

    def _drain_queue(self) -> None:
        while self._frames.get() is not _STOP:
            pass

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise RecorderError(
                f"Rekaman ke '{self.path}' gagal ({self._error}). "
                "Cek ruang disk dan izin tulis folder output, lalu coba rekam lagi."
            ) from self._error
