#!/usr/bin/env bash
# Headless API launcher for Linux/macOS (Synology, Docker, dev machines).
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"

exec "$PYTHON" run_api.py --host "$HOST" --port "$PORT" --workers 1 "$@"
