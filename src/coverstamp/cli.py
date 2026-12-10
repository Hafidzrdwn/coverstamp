import argparse
import sys
from pathlib import Path

from coverstamp.app import run_app
from coverstamp.config import ConfigError, load_config
from coverstamp.covers.prepare import CoverFileError, PrepareError, prepare_all
from coverstamp.tracking.models import (
    MODELS_DIR,
    ModelDownloadError,
    ModelMissingError,
    download_models,
)

DEFAULT_CONFIG = Path("config.toml")
COVERS_DIR = Path("assets") / "covers"
CACHE_DIR = Path("assets") / "cache"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coverstamp",
        description="Stamp cover album ke kotak dari dua tangan, lalu rekam jadi mp4.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    run = commands.add_parser("run", help="jalankan aplikasi live (webcam atau file video)")
    run.add_argument("--source", type=Path, help="file video pengganti webcam")
    run.add_argument("--config", type=Path, help="file config (default: config.toml)")

    commands.add_parser("prepare", help="siapkan aset cover ke assets/cache/")

    preview = commands.add_parser("preview", help="render grid preview dari gambar diam")
    preview.add_argument("--image", type=Path, required=True, help="foto untuk dites")
    preview.add_argument("--cover", help="id satu cover saja, misal c3")

    commands.add_parser("download-models", help="unduh model MediaPipe ke models/")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    match args.command:
        case "run":
            return _run(args.source, args.config)
        case "prepare":
            return _prepare()
        case "preview":
            return _not_implemented(7)
        case "download-models":
            return _download_models()
    return 1


def _run(source: Path | None, config_path: Path | None) -> int:
    if config_path is None and DEFAULT_CONFIG.is_file():
        config_path = DEFAULT_CONFIG
    try:
        cfg = load_config(config_path)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    return run_app(cfg, source)


def _prepare() -> int:
    try:
        prepare_all(COVERS_DIR, CACHE_DIR, MODELS_DIR)
    except (CoverFileError, PrepareError, ModelMissingError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def _not_implemented(phase: int) -> int:
    print(f"belum diimplementasi (fase {phase})")
    return 0


def _download_models() -> int:
    try:
        paths = download_models(MODELS_DIR)
    except ModelDownloadError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Selesai: {len(paths)} model ada di '{MODELS_DIR}'.")
    return 0
