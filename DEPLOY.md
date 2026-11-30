# Deployment / demo guide

The app now ships a headless FastAPI backend and a drop-in static frontend folder.

## Local run

```powershell
# Windows (venv already present)
.\.venvvideo\Scripts\python.exe run_api.py --host 0.0.0.0 --port 8000
```

```bash
# Linux/macOS
./run_api.sh
```

Open:

- Demo page: <http://localhost:8000/>
- API docs: <http://localhost:8000/docs>
- Health: <http://localhost:8000/health>

## Temporary browser UI (no frontend build needed yet)

`web/index.html` is a working demo app, not just a gallery. Anyone with the link
can: upload a video, pick one of the 11 effects (with its real parameters),
scrub a preview, render an MP4, and download it. Each browser gets its own
project stored in that browser's local storage, so multiple people can use the
same link without sharing projects.

The API mounts `web/` at `/static`, serves `index.html` at `/`, and the effect
showcase GIFs at `/gifs/`.

## Frontend hand-off

When the real frontend build arrives, replace the contents of `web/` with it:

```
web/index.html          <- entry page (served at /)
web/assets/...          <- served at /static/assets/...
```

No API code changes are needed. Keep CORS/route base paths the same (the API
uses absolute `/api/...` routes).

## Docker

```bash
docker compose up -d --build
docker compose logs -f videomerger
```

The image installs only `requirements-api.txt` (no Torch/SAM), adds system ffmpeg,
and runs a single uvicorn worker. `uploads/`, `output/` and `web/` are bind-mounted,
so frontend and media changes survive container rebuilds.

> Keep one worker: projects and jobs are kept in process memory.

## Synology NAS (DSM 7 + Container Manager)

1. Create `/volume1/docker/videomerger` and copy this project there (exclude
   `.venvvideo`, `__pycache__`, caches, and `effect_gifs.zip`).
2. SSH into the NAS:

   ```bash
   cd /volume1/docker/videomerger
   sudo docker compose up -d --build
   curl http://127.0.0.1:8000/health
   ```

3. DDNS: **Control Panel → External Access → DDNS** → e.g. `yourname.synology.me`.
4. TLS: **Security → Certificate → Let's Encrypt** for that hostname.
5. Reverse proxy: **Login Portal → Advanced → Reverse Proxy → Create**
   - Source: HTTPS, `yourname.synology.me`, 443
   - Destination: HTTP, `127.0.0.1`, 8000
   - No path prefix (all API routes are absolute).
6. Router: forward WAN 443 → NAS 443. Do **not** expose port 8000 directly
   (CORS is open and there is no authentication).

Demo links:

- <https://yourname.synology.me/> — demo/frontend
- <https://yourname.synology.me/docs> — API docs
- <https://yourname.synology.me/health> — health check

## Demo flow (sample video)

A sample clip is already in `uploads/`. From the docs page you can call the
endpoints in this order:

1. `POST /api/projects` → copy the returned `id`
2. `POST /api/projects/{id}/media` (multipart upload of the sample MP4)
3. `GET /api/projects/{id}/preview.png?time=0.5&width=480&height=270`
4. `POST /api/projects/{id}/export` → job id
5. `GET /api/jobs/{job_id}/download` → rendered MP4

A runnable script is provided:

```bash
python tools/demo_api.py --base http://localhost:8000
```

## Security note (before exposing publicly)

The backend has no authentication, wide-open CORS, in-memory project/job state,
and no upload quotas. For a CEO demo behind the reverse proxy this is fine.
Before public/product use, add auth, persistent storage, quotas, and rate limiting.
