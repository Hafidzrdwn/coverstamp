import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

TRIGGER_MODES = ("timer", "pinch")
TRANSITION_KINDS = ("hardcut", "punch", "flash")
SEG_MODELS = ("landscape", "multiclass")


class ConfigError(Exception):
    pass


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror: bool = True


@dataclass
class TriggerConfig:
    mode: str = "timer"
    interval_s: float = 4.0
    first_delay_s: float = 1.5
    pinch_threshold: float = 0.28
    pinch_release: float = 0.40
    pinch_hold_s: float = 0.10
    pinch_cooldown_s: float = 1.0


@dataclass
class BoxConfig:
    min_size_frac: float = 0.06
    min_aspect: float = 0.5
    color: str = "#39FF14"
    one_euro_min_cutoff: float = 1.0
    one_euro_beta: float = 0.01
    lost_reset_s: float = 0.3


@dataclass
class CoversConfig:
    order: list[str] = field(
        default_factory=lambda: ["c1", "c2", "c4", "c8", "c3", "c5", "c6", "c7"]
    )


@dataclass
class TransitionConfig:
    kind: str = "punch"


@dataclass
class OutputConfig:
    dir: str = "output"
    fps: int = 30
    crf: int = 18
    preset: str = "veryfast"


@dataclass
class PerfConfig:
    seg_model: str = "landscape"
    face_every: int = 1
    hand_scale: float = 0.5
    seg_scale: float = 0.5
    pipeline: bool = True


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    box: BoxConfig = field(default_factory=BoxConfig)
    covers: CoversConfig = field(default_factory=CoversConfig)
    transition: TransitionConfig = field(default_factory=TransitionConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    perf: PerfConfig = field(default_factory=PerfConfig)


def load_config(path: Path | None) -> AppConfig:
    if path is None:
        return AppConfig()
    raw = _read_toml(path)
    config = _build_app_config(raw)
    _validate_choices(config)
    return config


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"File config '{path}' tidak ditemukan. Cek path-nya di --config.")
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"Isi '{path}' bukan TOML yang valid: {error}.") from error


def _build_app_config(raw: dict[str, Any]) -> AppConfig:
    section_types = {f.name: f.default_factory for f in fields(AppConfig)}
    sections = {}
    for section_name, values in raw.items():
        if section_name not in section_types:
            raise ConfigError(
                f"Section [{section_name}] tidak dikenal di config. "
                f"Pilihan yang ada: {', '.join(section_types)}."
            )
        if not isinstance(values, dict):
            raise ConfigError(f"'{section_name}' harus berupa section [{section_name}].")
        sections[section_name] = _build_section(section_name, section_types[section_name], values)
    return AppConfig(**sections)


def _build_section(section_name: str, section_type: type, values: dict[str, Any]) -> Any:
    known_keys = {f.name for f in fields(section_type)}
    for key in values:
        if key not in known_keys:
            raise ConfigError(
                f"Key '{key}' di [{section_name}] tidak dikenal. "
                f"Pilihan yang ada: {', '.join(sorted(known_keys))}."
            )
    return section_type(**values)


def _validate_choices(config: AppConfig) -> None:
    _require_choice("trigger", "mode", config.trigger.mode, TRIGGER_MODES)
    _require_choice("transition", "kind", config.transition.kind, TRANSITION_KINDS)
    _require_choice("perf", "seg_model", config.perf.seg_model, SEG_MODELS)
    face_every = config.perf.face_every
    if isinstance(face_every, bool) or not isinstance(face_every, int) or face_every < 1:
        raise ConfigError(
            f"Nilai face_every = {face_every!r} di [perf] tidak valid. "
            "Isi bilangan bulat 1 atau lebih, misal face_every = 2."
        )
    for key in ("hand_scale", "seg_scale"):
        _require_scale(key, getattr(config.perf, key))
    if not isinstance(config.perf.pipeline, bool):
        raise ConfigError(
            f"Nilai pipeline = {config.perf.pipeline!r} di [perf] tidak valid. "
            "Isi true atau false, misal pipeline = true."
        )


def _require_scale(key: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 1:
        raise ConfigError(
            f"Nilai {key} = {value!r} di [perf] tidak valid. "
            f"Isi angka lebih dari 0 sampai 1, misal {key} = 0.5."
        )


def _require_choice(section: str, key: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ConfigError(
            f"Nilai {key} = {value!r} di [{section}] tidak valid. "
            f"Pilih salah satu: {', '.join(choices)}."
        )
