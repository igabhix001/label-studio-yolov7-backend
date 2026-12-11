# syntax=docker/dockerfile:1
ARG PYTHON_VERSION=3.11-slim
FROM python:${PYTHON_VERSION}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.7.1
ARG TORCHVISION_VERSION=0.22.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=9090 \
    WORKERS=1 \
    THREADS=1 \
    YOLOV7_DIR=/opt/yolov7 \
    MODEL_CONFIG_PATH=/app/config/model.yaml \
    ALLOWED_MODEL_DIRS=/models \
    MODEL_DIR=/tmp/ls-ml-cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    TORCH_HOME=/tmp/torch \
    HOME=/tmp

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch first from the chosen CPU or CUDA wheel index so subsequent
# pip requirements do not overwrite the index-specific PyTorch build.
RUN pip install --upgrade pip \
    && pip install \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        --index-url "${TORCH_INDEX_URL}"

COPY requirements.txt .
RUN pip install -r requirements.txt

# Obtain pinned official WongKinYiu/yolov7 commit and apply minimal recorded patches
# while preserving LICENSE.md inside /opt/yolov7.
COPY patches/ ./patches/
COPY scripts/setup_yolov7.py ./scripts/setup_yolov7.py
RUN python scripts/setup_yolov7.py --target /opt/yolov7 --prune-for-inference

# Copy runtime application modules only (no models, secrets, tests, or docs).
COPY backend/ ./backend/
COPY model.py _wsgi.py THIRD_PARTY_NOTICES.md ./
COPY configs/model.example.yaml ./configs/model.example.yaml

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --home-dir /tmp --shell /sbin/nologin appuser \
    && mkdir -p /app/config /models /tmp/ls-ml-cache /tmp/matplotlib /tmp/torch \
    && chown -R 10001:10001 /app /tmp/ls-ml-cache /tmp/matplotlib /tmp/torch

USER 10001:10001

EXPOSE 9090

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import os, sys, urllib.request; port = os.environ.get('PORT', '9090'); resp = urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5); sys.exit(0 if resp.status == 200 else 1)"

CMD ["sh", "-c", "exec gunicorn --bind :${PORT:-9090} --workers ${WORKERS:-1} --threads ${THREADS:-1} --timeout 120 _wsgi:app"]
