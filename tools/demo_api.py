"""End-to-end API demo: upload a sample, create a project, export, download.

Usage:
    python tools/demo_api.py --base http://localhost:8000
    python tools/demo_api.py --base https://yourname.synology.me --media path/to/clip.mp4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument("--media", default=None)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    base = args.base.rstrip("/")
    media = Path(args.media) if args.media else next(
        (p for p in (ROOT / "uploads").glob("*.mp4")), None)
    if media is None or not media.exists():
        print("No sample MP4 found; pass --media path/to/clip.mp4")
        return 1

    session = requests.Session()
    health = session.get(f"{base}/api/health", timeout=15)
    health.raise_for_status()
    print("health:", health.json())

    project = session.post(f"{base}/api/projects", json={
        "name": "Synology demo", "width": 320, "height": 240, "fps": 12,
    }, timeout=30)
    project.raise_for_status()
    pid = project.json()["id"]
    print("project:", pid)

    with media.open("rb") as handle:
        upload = session.post(f"{base}/api/projects/{pid}/media",
                              files={"file": (media.name, handle)}, timeout=120)
    upload.raise_for_status()
    print("media uploaded:", upload.json()["media"]["kind"])

    preview = session.get(f"{base}/api/projects/{pid}/preview.png",
                          params={"time": 0.2, "width": 480, "height": 270}, timeout=60)
    preview.raise_for_status()
    preview_path = ROOT / "output" / "demo_preview.png"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_bytes(preview.content)
    print(f"preview saved: {preview_path.relative_to(ROOT)}")

    job = session.post(f"{base}/api/projects/{pid}/export",
                       json={"output_name": "demo.mp4", "fps": 12}, timeout=30)
    job.raise_for_status()
    jid = job.json()["id"]
    print("export job:", jid)

    deadline = time.time() + args.timeout
    while time.time() < deadline:
        status = session.get(f"{base}/api/jobs/{jid}", timeout=30).json()
        state = status.get("status")
        print("  status:", state, status.get("progress", ""))
        if state == "done":
            break
        if state in {"failed", "cancelled"}:
            print("export failed:", status)
            return 1
        time.sleep(1)
    else:
        print("export timed out")
        return 1

    rendered = session.get(f"{base}/api/jobs/{jid}/download", timeout=120)
    rendered.raise_for_status()
    output_path = ROOT / "output" / "demo_output.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(rendered.content)
    print(f"video saved: {output_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
