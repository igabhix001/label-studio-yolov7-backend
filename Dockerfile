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

# Install PyTorch first from the chosen CPU or CUDA wheel index, then lock the
# exact installed torch/torchvision versions via pip constraints so requirements.txt
# never silently replaces overridden wheels.
RUN pip install --upgrade pip \
    && pip install --resume-retries 5 --timeout 60 \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        --index-url "${TORCH_INDEX_URL}"

COPY patches/ ./patches/
COPY scripts/setup_yolov7.py scripts/setup_label_studio_ml.py ./scripts/
COPY requirements.txt .
RUN grep -vE '^(torch|torchvision)==.*' requirements.txt > /tmp/requirements-no-torch.txt \
    && python -c "import torch, torchvision; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}')" | tee /tmp/torch-constraints.txt \
    && pip install -c /tmp/torch-constraints.txt -r /tmp/requirements-no-torch.txt \
    && python scripts/setup_label_studio_ml.py --constraints /tmp/torch-constraints.txt \
    && pip check \
    && rm -f /tmp/requirements-no-torch.txt /tmp/torch-constraints.txt

# Obtain pinned official WongKinYiu/yolov7 commit and apply minimal recorded patches
# while preserving LICENSE.md inside /opt/yolov7.
RUN python scripts/setup_yolov7.py --target /opt/yolov7 --prune-for-inference

# Copy runtime application modules, notices, and verbatim upstream license texts.
COPY backend/ ./backend/
COPY licenses/ ./licenses/
COPY model.py _wsgi.py THIRD_PARTY_NOTICES.md ./
COPY configs/model.example.yaml ./configs/model.example.yaml

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --home-dir /tmp --shell /sbin/nologin appuser \
    && mkdir -p /app/config /models /tmp/ls-ml-cache /tmp/matplotlib /tmp/torch \
    && chown -R 10001:10001 /app /tmp/ls-ml-cache /tmp/matplotlib /tmp/torch

USER 10001:10001

EXPOSE 9090

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD ["python", "-m", "backend.healthcheck"]

CMD ["sh", "-c", "exec gunicorn --bind :${PORT:-9090} --workers ${WORKERS:-1} --threads ${THREADS:-1} --timeout 120 _wsgi:app"]
