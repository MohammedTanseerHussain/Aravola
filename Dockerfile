# Headless API image for the VideoMerger backend.
# Build from the project root:  docker build -t videomerger-api:latest .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FFMPEG_BINARY=/usr/bin/ffmpeg \
    FFPROBE_BINARY=/usr/bin/ffprobe

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY . .
RUN mkdir -p uploads output/jobs output/previews web

EXPOSE 8000

# Single worker: projects and jobs are kept in process memory.
CMD ["python", "run_api.py", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
