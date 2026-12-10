import urllib.error
import urllib.request
from pathlib import Path

MODELS_DIR = Path("models")
DOWNLOAD_COMMAND = "uv run coverstamp download-models"
CHUNK_BYTES = 256 * 1024

# Links from the official MediaPipe solution pages (hand_landmarker, face_landmarker,
# image_segmenter); they now point to Hugging Face instead of storage.googleapis.com.
MODELS: dict[str, str] = {
    "hand_landmarker.task": (
        "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full"
        "/resolve/main/hand_landmarker.task"
    ),
    "face_landmarker.task": (
        "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker"
        "/resolve/main/face_landmarker.task"
    ),
    "selfie_segmenter_landscape.tflite": (
        "https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Landscape"
        "/resolve/main/selfie_segmenter_landscape.tflite"
    ),
    "selfie_multiclass_256x256.tflite": (
        "https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass"
        "/resolve/main/selfie_multiclass_256x256.tflite"
    ),
}


class ModelMissingError(Exception):
    pass


class ModelDownloadError(Exception):
    pass


def require_model(models_dir: Path, name: str) -> Path:
    path = models_dir / name
    if not path.is_file():
        raise ModelMissingError(
            f"Model '{name}' tidak ada di folder '{models_dir}', "
            f"jalankan `{DOWNLOAD_COMMAND}` dulu."
        )
    return path


def download_models(models_dir: Path) -> list[Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url in MODELS.items():
        path = models_dir / name
        if path.is_file():
            print(f"{name}: sudah ada, dilewati")
        else:
            _download(url, path)
        paths.append(path)
    return paths


def _download(url: str, destination: Path) -> None:
    partial = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=30) as response, partial.open("wb") as file:
            total_bytes = int(response.headers.get("Content-Length", 0))
            done_bytes = 0
            while chunk := response.read(CHUNK_BYTES):
                file.write(chunk)
                done_bytes += len(chunk)
                _print_progress(destination.name, done_bytes, total_bytes)
        print()
    except (urllib.error.URLError, TimeoutError) as error:
        partial.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Gagal mengunduh {destination.name} ({error}). "
            f"Cek koneksi internet, lalu jalankan `{DOWNLOAD_COMMAND}` lagi."
        ) from error
    partial.replace(destination)


def _print_progress(name: str, done_bytes: int, total_bytes: int) -> None:
    done_mb = done_bytes / 1_000_000
    if total_bytes:
        percent = 100 * done_bytes / total_bytes
        print(f"\r{name}: {done_mb:.1f}/{total_bytes / 1_000_000:.1f} MB ({percent:.0f}%)", end="")
    else:
        print(f"\r{name}: {done_mb:.1f} MB", end="")
