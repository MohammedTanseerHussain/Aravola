#!/bin/sh
# One-shot Synology setup for the Aravola headless demo.
# Paste this into a DSM SSH terminal logged in as an administrator.
# It downloads the code from GitHub, builds the container, and checks /health.
set -eu

APP=/volume1/docker/videomerger
REPO=https://github.com/MohammedTanseerHussain/Aravola.git
ARCHIVE=https://github.com/MohammedTanseerHussain/Aravola/archive/refs/heads/video-software.tar.gz

echo "== Aravola Synology setup =="
SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: docker not found. Install Container Manager from Package Center, then re-run."
  exit 1
fi

$SUDO mkdir -p "$APP"
if [ "$(id -u)" -ne 0 ]; then $SUDO chown -R "$(id -un)" "$APP"; fi
cd "$APP"

echo "== Fetching code (video-software) =="
if [ -d .git ]; then
  git fetch origin video-software
  git reset --hard origin/video-software
elif command -v git >/dev/null 2>&1; then
  git clone -b video-software "$REPO" .
else
  echo "git not installed; downloading source archive..."
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$ARCHIVE" -o /tmp/aravola-video.tar.gz
  else
    wget -O /tmp/aravola-video.tar.gz "$ARCHIVE"
  fi
  tar -xzf /tmp/aravola-video.tar.gz --strip-components=1 -C "$APP"
fi

$SUDO mkdir -p uploads output/jobs output/previews web
$SUDO chmod -R 777 uploads output

if docker compose version >/dev/null 2>&1; then
  COMPOSE="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE="docker-compose"
else
  echo "ERROR: docker compose not available. Update Container Manager, then re-run."
  exit 1
fi

echo "== Building and starting container =="
$SUDO $COMPOSE up -d --build

echo "== Waiting for /health =="
OK=0
for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
  if command -v curl >/dev/null 2>&1; then
    curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && OK=1 && break
  else
    wget -qO- http://127.0.0.1:8000/health >/dev/null 2>&1 && OK=1 && break
  fi
  sleep 5
done

if [ "$OK" -eq 0 ]; then
  echo "ERROR: health check failed. Logs:"
  $SUDO $COMPOSE logs --tail=60
  exit 1
fi

echo ""
echo "== DONE =="
echo "Local demo:  http://<NAS-IP>:8000/"
echo "API docs:    http://<NAS-IP>:8000/docs"
echo ""
echo "For a PUBLIC link, in DSM do:"
echo "  1) Control Panel > External Access > DDNS  (e.g. myname.synology.me)"
echo "  2) Security > Certificate > Let's Encrypt  (same hostname)"
echo "  3) Login Portal > Advanced > Reverse Proxy:"
echo "       Source HTTPS myname.synology.me : 443"
echo "       Destination HTTP 127.0.0.1 : 8000   (no path prefix)"
echo "  4) Router: forward WAN 443 -> NAS 443. Do NOT expose 8000 directly."
