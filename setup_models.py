"""Download the optional models used by the complete gold-outline subsystem.

Run once after installing requirements-vision.txt:

    python setup_models.py
"""
from pathlib import Path
from urllib.request import urlretrieve

from ultralytics import YOLO

root = Path(__file__).resolve().parent / "assets" / "models"
root.mkdir(parents=True, exist_ok=True)


def download(url: str, filename: str) -> None:
    target = root / filename
    if target.exists():
        print(f"{filename}: already present")
        return
    tmp = target.with_suffix(".download")
    print(f"{filename}: downloading…")
    urlretrieve(url, tmp)
    tmp.replace(target)
    print(f"{filename}: done")


download(
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
    "sam2.1_hiera_small.pt",
)

# YOLOv8m-seg is fetched by ultralytics into the models folder.
yolo = root / "yolov8m-seg.pt"
if not yolo.exists():
    print("yolov8m-seg.pt: downloading…")
    previous = Path.cwd()
    import os

    os.chdir(root)
    try:
        YOLO("yolov8m-seg.pt")
    finally:
        os.chdir(previous)
else:
    print("yolov8m-seg.pt: already present")

# OSNet ReID weights (identity verification in the hybrid tracker).
reid = root / "osnet_x0_25_msmt17.pth"
if not reid.exists():
    print("osnet_x0_25_msmt17.pth: downloading…")
    import gdown

    gdown.download(
        "https://drive.google.com/uc?id=1rb8UN5ZzPKRc_xvtHlyDh-cSz88YX9hs",
        str(reid.with_suffix(".download")),
        quiet=False,
    )
    reid.with_suffix(".download").replace(reid)
else:
    print("osnet_x0_25_msmt17.pth: already present")
