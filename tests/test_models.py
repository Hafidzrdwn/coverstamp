from pathlib import Path

import pytest

from coverstamp.tracking.models import MODELS, ModelMissingError, require_model


def test_require_model_missing_message(tmp_path: Path) -> None:
    with pytest.raises(ModelMissingError, match="download-models"):
        require_model(tmp_path, "hand_landmarker.task")


def test_require_model_returns_existing_path(tmp_path: Path) -> None:
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"x")

    assert require_model(tmp_path, "hand_landmarker.task") == model


def test_models_list_matches_spec() -> None:
    assert set(MODELS) == {
        "hand_landmarker.task",
        "face_landmarker.task",
        "selfie_segmenter_landscape.tflite",
        "selfie_multiclass_256x256.tflite",
    }
