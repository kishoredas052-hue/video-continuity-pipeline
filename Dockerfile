FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    MEDIA_STORAGE_DIR=/tmp/video_pipeline_media

# Install ffmpeg for real last-frame extraction, then clean apt caches to keep image small
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source and mobile web UI
COPY main.py .
COPY app/ ./app/
COPY static/ ./static/

# Run as a non-root user and ensure temporary media directory is writable
RUN adduser --disabled-password --gecos "" --uid 10001 appuser \
    && mkdir -p "${MEDIA_STORAGE_DIR}" \
    && chown -R appuser:appuser /app "${MEDIA_STORAGE_DIR}"
USER appuser

EXPOSE 8000

# exec ensures uvicorn receives SIGTERM directly for clean shutdown on Render
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
