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

A one-shot installer is provided as `deploy_synology.sh` (see below).

1. Create `/volume1/docker/videomerger` and copy this project there (exclude
   `.venvvideo`, `__pycache__`, caches, and `effect_gifs.zip`).
2. SSH into the NAS:

   ```bash
   cd /volume1/docker/videomerger
   sudo docker compose up -d --build
   curl http://127.0.0.1:8000/health
   ```

### Permanent public link (DDNS + HTTPS + reverse proxy)

Do these in DSM after the container is running. Do **not** expose port 8000
directly — only 443 through the reverse proxy.

1. **DDNS** — Control Panel → External Access → DDNS → Add:
   - Provider: Synology (`synology.me`)
   - Hostname: e.g. `aravola-demo.synology.me`
   - It must show a green/connected status. If it cannot update, your ISP may
     use CGNAT and you need the Cloudflare Tunnel alternative instead.
2. **Certificate** — Security → Certificate → Let's Encrypt → Add:
   - Domain name: the exact DDNS hostname from step 1
   - Set it as the **default certificate** if asked.
3. **Reverse proxy** — Login Portal (or Control Panel) → Advanced → Reverse Proxy → Create:
   - Source: HTTPS, `aravola-demo.synology.me`, port `443`
   - Destination: HTTP, `127.0.0.1`, port `8000`
   - No path prefix (all API routes are absolute like `/api/...`).
   - Advanced → Headers: enable **WebSocket** if available (not required).
4. **Router port forward** — log in to your router (e.g. `192.168.1.1`):
   - WAN/External port **443** → internal IP **192.168.1.100** port **443** (TCP)
   - Do not forward 8000, 5000 or 5001.
   - If your ISP blocks 443/CGNAT, use a Cloudflare Tunnel instead.
5. **Test from outside your LAN** — on a phone with mobile data (Wi‑Fi off):
   `https://aravola-demo.synology.me/` and `https://aravola-demo.synology.me/health`

If step 5 fails, the usual causes are: router forward wrong, DDNS not updated,
ISP CGNAT, or certificate not attached to the reverse proxy.

### Alternative: permanent public link with your own domain and NO port forwarding

Use a Cloudflare Named Tunnel. The NAS still hosts everything; a `cloudflared`
container opens an outbound connection to Cloudflare, so no router changes and
no inbound ports are needed. Cloudflare also provides the HTTPS certificate.

1. **Cloudflare account** — sign up free at <https://dash.cloudflare.com/sign-up>.
2. **Add your GoDaddy domain** to Cloudflare (free plan) → choose the **Free** plan →
   Cloudflare scans existing DNS records.
3. **Change nameservers at GoDaddy** to the two nameservers Cloudflare gives you.
   Wait for Cloudflare to show "Active" (can take a few hours).
4. **Create a tunnel** — Cloudflare dashboard → **Zero Trust** → **Networks → Tunnels**
   → Create a tunnel → **Cloudflared** → name it `aravola` → copy the token
   shown in the Docker command (the long `eyJ...` string).
5. **Public hostname** on that tunnel:
   - Subdomain: `demo`
   - Domain: your GoDaddy domain
   - Service: **HTTP**, URL `videomerger:8000` (or `192.168.1.100:8000`)
6. **On the NAS**, in `/volume1/docker/videomerger`, create `.env` containing:
   ```
   TUNNEL_TOKEN=eyJ...your_token_here
   ```
   (Keep this secret — never paste it in chat or commit it; `.gitignore` excludes it.)
7. Start the tunnel container:
   ```bash
   cd /volume1/docker/videomerger
   sudo docker compose -f docker-compose.yml -f docker-compose.tunnel.yml up -d
   sudo docker compose logs -f cloudflared
   ```
   Wait until the log says `Registered tunnel connection`.
8. Share `https://demo.yourdomain.com/`. To verify from outside, use a phone on
   mobile data. No DDNS, reverse proxy, port forward or Let's Encrypt needed.

To stop the tunnel later:
```bash
sudo docker compose -f docker-compose.yml -f docker-compose.tunnel.yml down
```

### Sharing via a colleague's router (Tailscale)

This keeps the app on **your NAS** but uses a **colleague's router's public IP**.
The colleague's router can only forward to a device on **his** network, so the
setup is:

```
internet → colleague router :443 → device on his LAN (reverse proxy) → NAS over Tailscale :8000
```

1. On your NAS, set `TS_AUTHKEY=<key>` in `.env` and start Tailscale:
   ```bash
   cd /volume1/docker/videomerger
   sudo docker compose -f docker-compose.yml -f docker-compose.tailscale.yml up -d tailscale
   sudo docker logs aravola-tailscale
   ```
   Find the NAS's Tailscale IP (`100.x.y.z`) in the Tailscale admin console.
2. On a device at your colleague's home (PC/Raspberry Pi), install Tailscale
   with the **same account/tailnet** so it can reach the NAS's `100.x.y.z`.
3. On that device, run a reverse proxy to `http://100.x.y.z:8000` (Caddy or nginx),
   listening on LAN port 443 or 8080.
4. In the colleague's router admin → Port Forwarding / Virtual Servers:
   - WAN/external port **443** → internal IP = that device's LAN IP → internal port 443/8080, TCP.
5. Share `https://<colleague-public-ip>/` (add a hostname/cert if HTTPS is needed).
   The app is still hosted on your NAS; the colleague's router is only the front door.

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
