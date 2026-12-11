from pathlib import Path

import pytest

from coverstamp.config import ConfigError, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def write_toml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_from_empty_file(tmp_path: Path) -> None:
    cfg = load_config(write_toml(tmp_path, ""))

    assert cfg.trigger.interval_s == 4.0
    assert cfg.trigger.first_delay_s == 1.5
    assert cfg.box.color == "#39FF14"
    assert cfg.covers.order == ["c1", "c2", "c4", "c8", "c3", "c5", "c6", "c7"]
    assert cfg.output.fps == 30
    assert cfg.box.min_aspect == 0.5
    assert cfg.trigger.pinch_hold_s == 0.10


def test_none_path_gives_defaults(tmp_path: Path) -> None:
    assert load_config(None) == load_config(write_toml(tmp_path, ""))


def test_repo_config_matches_defaults(tmp_path: Path) -> None:
    assert load_config(REPO_ROOT / "config.toml") == load_config(write_toml(tmp_path, ""))


def test_values_override_defaults(tmp_path: Path) -> None:
    cfg = load_config(write_toml(tmp_path, '[trigger]\nmode = "pinch"\ninterval_s = 2.5\n'))

    assert cfg.trigger.mode == "pinch"
    assert cfg.trigger.interval_s == 2.5
    assert cfg.trigger.first_delay_s == 1.5


def test_unknown_key_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="foo"):
        load_config(write_toml(tmp_path, "[trigger]\nfoo = 1\n"))


def test_unknown_section_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="audio"):
        load_config(write_toml(tmp_path, "[audio]\nvolume = 1\n"))


def test_invalid_mode_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="mode"):
        load_config(write_toml(tmp_path, '[trigger]\nmode = "beat"\n'))


def test_invalid_transition_kind_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="kind"):
        load_config(write_toml(tmp_path, '[transition]\nkind = "fade"\n'))


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="tidak ditemukan"):
        load_config(tmp_path / "nope.toml")


def test_broken_toml_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(write_toml(tmp_path, "[trigger\n"))


def test_unknown_seg_model_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="seg_model"):
        load_config(write_toml(tmp_path, '[perf]\nseg_model = "huge"\n'))


@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_face_every_must_be_positive_integer(tmp_path: Path, value: str) -> None:
    with pytest.raises(ConfigError, match="face_every"):
        load_config(write_toml(tmp_path, f"[perf]\nface_every = {value}\n"))


@pytest.mark.parametrize("key", ["hand_scale", "seg_scale"])
@pytest.mark.parametrize("value", ["0", "-0.5", "1.5", "true", '"half"'])
def test_tracking_scales_must_be_between_zero_and_one(tmp_path: Path, key: str, value: str) -> None:
    with pytest.raises(ConfigError, match=key):
        load_config(write_toml(tmp_path, f"[perf]\n{key} = {value}\n"))


def test_tracking_scale_accepts_whole_one(tmp_path: Path) -> None:
    assert load_config(write_toml(tmp_path, "[perf]\nhand_scale = 1\n")).perf.hand_scale == 1


@pytest.mark.parametrize("value", ["1", '"ya"'])
def test_pipeline_must_be_true_or_false(tmp_path: Path, value: str) -> None:
    with pytest.raises(ConfigError, match="pipeline"):
        load_config(write_toml(tmp_path, f"[perf]\npipeline = {value}\n"))


def test_pipeline_can_be_turned_off(tmp_path: Path) -> None:
    assert load_config(write_toml(tmp_path, "[perf]\npipeline = false\n")).perf.pipeline is False
