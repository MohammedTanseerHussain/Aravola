
"""Central configuration and filesystem layout.

All paths are resolved from the project root.

Supports:
- macOS (Apple Silicon and Intel)
- Windows
- Linux
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path


# ---------------------------------------------------------------------------
# PROJECT ROOT AND DIRECTORIES
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

ASSETS = ROOT / "assets"
MODELS = ASSETS / "models"
ACCESSORIES = ASSETS / "accessories"
REFERENCE = ASSETS / "reference"

UPLOADS = ROOT / "uploads"
OUTPUT = ROOT / "output"
JOBS = OUTPUT / "jobs"
PREVIEWS = OUTPUT / "previews"


# Create required directories automatically.
for directory in (
    ASSETS,
    MODELS,
    ACCESSORIES,
    REFERENCE,
    UPLOADS,
    OUTPUT,
    JOBS,
    PREVIEWS,
):
    directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# CROSS-PLATFORM EXECUTABLE DETECTION
# ---------------------------------------------------------------------------

def _find_executable(
    names: tuple[str, ...],
    candidates: tuple[str, ...] = (),
) -> str | None:
    """Find an executable using PATH and common installation locations."""

    # First check PATH.
    for name in names:
        found = shutil.which(name)
        if found:
            return found

    # Then check common absolute paths.
    for candidate in candidates:
        path = Path(candidate).expanduser()

        if path.is_file() and os.access(path, os.X_OK):
            return str(path)

    return None


# ---------------------------------------------------------------------------
# IMAGEMAGICK CONFIGURATION
# ---------------------------------------------------------------------------

IMAGEMAGICK_BINARY = _find_executable(
    names=("magick", "convert"),
    candidates=(
        # Apple Silicon macOS
        "/opt/homebrew/bin/magick",
        "/opt/homebrew/bin/convert",

        # Intel macOS
        "/usr/local/bin/magick",
        "/usr/local/bin/convert",

        # Linux
        "/usr/bin/magick",
        "/usr/bin/convert",

        # Windows
        r"C:\Program Files\ImageMagick-7.1.2-Q16-HDRI\magick.exe",
        r"C:\Program Files\ImageMagick-7.1.2-Q16\magick.exe",
    ),
)

if IMAGEMAGICK_BINARY:
    os.environ["IMAGEMAGICK_BINARY"] = IMAGEMAGICK_BINARY
else:
    # Remove any stale Windows path on macOS/Linux.
    os.environ.pop("IMAGEMAGICK_BINARY", None)


# ---------------------------------------------------------------------------
# ASSET DISCOVERY
# ---------------------------------------------------------------------------

def _first_existing(*candidates: Path | None) -> Path | None:
    """Return the first existing file."""

    for candidate in candidates:
        if candidate and candidate.is_file():
            return candidate

    return None


# ---------------------------------------------------------------------------
# COMPUTER VISION MODELS
# ---------------------------------------------------------------------------

HAAR_CASCADE = _first_existing(
    MODELS / "haarcascade_frontalface_default.xml",
)

SEGMENTER_MODEL = _first_existing(
    MODELS / "selfie_segmenter.tflite",
)

# Prefer the more capable medium segmentation model when it is installed.
# Keep the nano model as a safe fallback so existing installations continue
# to work without requiring an immediate model download.
YOLO_MODEL = _first_existing(
    MODELS / "yolov8m-seg.pt",
    MODELS / "yolov8n-seg.pt",
)


# ---------------------------------------------------------------------------
# ACCESSORY ASSETS
# ---------------------------------------------------------------------------

GLASSES_PIXEL = _first_existing(
    ACCESSORIES / "glasses_pixel.png",
)

GLASSES_REAL = _first_existing(
    ACCESSORIES / "glasses_real.png",
)

CHAIN_PIXEL = _first_existing(
    ACCESSORIES / "chain_pixel.png",
)

CHAIN_REAL = _first_existing(
    ACCESSORIES / "chain_real.png",
)

CAP = _first_existing(
    ACCESSORIES / "cap_pixel.png",
)


# ---------------------------------------------------------------------------
# VIDEO AND AUDIO SETTINGS
# ---------------------------------------------------------------------------

OUTPUT_FPS = 30

AUDIO_SAMPLE_RATE = 44100


# ---------------------------------------------------------------------------
# SUPPORTED MEDIA EXTENSIONS
# ---------------------------------------------------------------------------

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".m4v",
    ".mpg",
    ".mpeg",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".aac",
    ".m4a",
    ".flac",
    ".ogg",
}


# ---------------------------------------------------------------------------
# FFMPEG CONFIGURATION
# ---------------------------------------------------------------------------

def ffmpeg_binary() -> str:
    """Return a usable FFmpeg executable."""

    env = os.environ.get("FFMPEG_BINARY")

    if env:
        env_path = Path(env).expanduser()

        if env_path.is_file():
            return str(env_path)

        found = shutil.which(env)

        if found:
            return found

    found = _find_executable(
        names=("ffmpeg", "ffmpeg.exe"),
        candidates=(
            # Apple Silicon
            "/opt/homebrew/bin/ffmpeg",

            # Intel macOS
            "/usr/local/bin/ffmpeg",

            # Linux
            "/usr/bin/ffmpeg",

            # Windows
            r"C:\ffmpeg\bin\ffmpeg.exe",
            r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        ),
    )

    if found:
        return found

    # MoviePy / imageio-ffmpeg bundled executable.
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()

        if bundled and Path(bundled).is_file():
            return str(bundled)

    except Exception:
        pass

    return "ffmpeg"


# ---------------------------------------------------------------------------
# FFPROBE CONFIGURATION
# ---------------------------------------------------------------------------

def ffprobe_binary() -> str:
    """Return a usable FFprobe executable."""

    env = os.environ.get("FFPROBE_BINARY")

    if env:
        env_path = Path(env).expanduser()

        if env_path.is_file():
            return str(env_path)

        found = shutil.which(env)

        if found:
            return found

    found = _find_executable(
        names=("ffprobe", "ffprobe.exe"),
        candidates=(
            # Apple Silicon
            "/opt/homebrew/bin/ffprobe",

            # Intel macOS
            "/usr/local/bin/ffprobe",

            # Linux
            "/usr/bin/ffprobe",

            # Windows
            r"C:\ffmpeg\bin\ffprobe.exe",
            r"C:\Program Files\ffmpeg\bin\ffprobe.exe",
        ),
    )

    if found:
        return found

    # Try FFprobe beside the detected FFmpeg executable.
    ffmpeg_path = Path(ffmpeg_binary())

    for filename in ("ffprobe", "ffprobe.exe"):
        sibling = ffmpeg_path.with_name(filename)

        if sibling.is_file() and os.access(sibling, os.X_OK):
            return str(sibling)

    return "ffprobe"


# ---------------------------------------------------------------------------
# CONFIGURATION DIAGNOSTICS
# ---------------------------------------------------------------------------

def print_configuration() -> None:
    """Print important configuration paths for troubleshooting."""

    print("\n========== ARAVOLA CONFIGURATION ==========")

    print("Project root:", ROOT)
    print("Assets:", ASSETS)
    print("Models:", MODELS)
    print("Uploads:", UPLOADS)
    print("Output:", OUTPUT)

    print("\nImageMagick:", IMAGEMAGICK_BINARY or "NOT FOUND")
    print("FFmpeg:", ffmpeg_binary())
    print("FFprobe:", ffprobe_binary())

    print("\nHaar Cascade:", HAAR_CASCADE or "NOT FOUND")
    print("Segmentation model:", SEGMENTER_MODEL or "NOT FOUND")
    print("YOLO model:", YOLO_MODEL or "NOT FOUND")

    print("\n===========================================\n")


if __name__ == "__main__":
    print_configuration()
