from pathlib import Path

import cv2
import pytest

from coverstamp import app
from coverstamp.app import run_app
from coverstamp.config import AppConfig


class ClosedWebcam:
    def __init__(self, index: int, backend: int) -> None:
        pass

    def isOpened(self) -> bool:
        return False

    def release(self) -> None:
        pass


def test_missing_model_is_reported_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(app, "MODELS_DIR", tmp_path)

    assert run_app(AppConfig(), None) == 1
    assert "uv run coverstamp download-models" in capsys.readouterr().err


def test_camera_that_cannot_open_is_reported_not_raised(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(app, "require_model", lambda models_dir, name: models_dir / name)
    monkeypatch.setattr(app, "load_assets", lambda cache_dir, specs: {})
    monkeypatch.setattr(cv2, "VideoCapture", ClosedWebcam)

    assert run_app(AppConfig(), None) == 1
    assert "izin kamera" in capsys.readouterr().err
