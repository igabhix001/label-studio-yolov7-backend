# Installation & Verification Guide

This guide provides step-by-step instructions to install, build, start, and verify the YOLOv7 Label Studio ML backend from a clean checkout.

> **Production vs. Development Environments:** Follow Sections 1–7 for Linux Docker/Compose production deployments (where AWS or Linux hosts build and run the container directly). Use Section 8 only if you need a local Python virtual environment on Windows/Linux for unit tests or weight verification scripts without Docker.

---

## 1. Prerequisites (Linux Docker Host)

- **Git** (to clone this repository)
- **Docker Engine** (`24+` recommended; verified on Docker `29.8.2`) and **Docker Compose v2** (`docker compose version`)
- **Python 3.11+** on the host only if running `scripts/download_public_weights.py` or `scripts/smoke_test.py` locally (alternatively, run `smoke_test.py` via a one-off Python container or download verified checkpoints with `curl` + `sha256sum`)
- **GPU Only:** NVIDIA GPU + host NVIDIA Driver + **NVIDIA Container Toolkit** (`nvidia-ctk` configured for Docker)
  - Verified baseline (`label-studio-yolov7-backend:cu118`): PyTorch `2.7.1+cu118` / `torchvision 0.22.1+cu118`, tested on `NVIDIA GeForce RTX 3050` with Driver `537.70` (driver CUDA `12.2`).
  - Older or newer drivers: CUDA `11.8` runtime wheels generally support NVIDIA Driver `>=520` on Linux; if using newer GPUs/drivers with CUDA 12.x/13.x on AWS, override `TORCH_INDEX_URL`, `TORCH_VERSION`, and `TORCHVISION_VERSION` build-args and re-run `pip check` and smoke tests.

---

## 2. Clone the Repository

```bash
git clone https://github.com/igabhix001/label-studio-yolov7-backend.git
cd label-studio-yolov7-backend
```

---

## 3. Download Verified Public Checkpoints (Testing Baseline)

Download the official `WongKinYiu/yolov7` weights (`yolov7.pt` and/or `yolov7-tiny.pt`). The helper script downloads to a temporary `.part` file, verifies SHA-256 before writing the final `.pt` file, and leaves existing valid weights intact on error:

```bash
python3 scripts/download_public_weights.py --weights yolov7.pt yolov7-tiny.pt
```

Expected verified digests:
- `models/yolov7.pt` — `75,587,165` bytes — SHA-256 `d1ac3c74eb96a3eec77949c0f37a06bc272756606ff011d9353f7abff4e0c71d`
- `models/yolov7-tiny.pt` — `12,639,769` bytes — SHA-256 `0fa1423606133c06362ec716029dade1169d5631e83195b75d8efa66d2ee0b77`

*(Skip or replace these files with your own trusted custom checkpoint later by following [`docs/MODEL_REPLACEMENT.md`](./MODEL_REPLACEMENT.md).)*

---

## 4. Prepare External Configuration & Environment Variables

Create the external YAML configuration and untracked `.env` file:

```bash
cp configs/model.example.yaml configs/model.yaml
cp .env.example .env
chmod 600 .env
```

Edit `configs/model.yaml` (check `model.device`: `auto`, `cpu`, or `cuda:0`) and `.env`:

- **Mandatory in `docker-compose.yml`:** Set strong unique values for `ML_SERVER_BASIC_AUTH_USER` and `ML_SERVER_BASIC_AUTH_PASS`.
- Set `LABEL_STUDIO_URL`, `LABEL_STUDIO_API_KEY`, and `IMAGE_ALLOWED_ORIGINS` as documented in [`docs/CONFIGURATION.md`](./CONFIGURATION.md).
- Keep `BIND_ADDRESS=127.0.0.1` when fronting with Nginx/Caddy/ALB TLS termination on the host.

---

## 5. Build & Start the Docker Container

The image build automatically:
1. Installs PyTorch + `torchvision` from `TORCH_INDEX_URL`, upgrades `setuptools==84.2.1`, locks exact PyTorch wheel versions via `/tmp/torch-constraints.txt`, installs `requirements.txt`, and installs the pinned `label-studio-ml` SDK with `patches/label_studio_ml_semver.patch` (`pip check` verified).
2. Clones `WongKinYiu/yolov7` at `a207844b1ce82d204ab36d87d496728d3d2348e7` and applies `patches/yolov7_torch26_weights_only.patch`.
3. Preserves `licenses/` and `THIRD_PARTY_NOTICES.md`, switches to non-root user `appuser` (`uid=10001`), and enables read-only/dropped-capability defaults in Compose.

> **Important:** `yolov7-backend` (CPU) and `yolov7-backend-gpu` (GPU) both bind port `9090`. Start **only one** service at a time unless separate `PORT` values are set.

### CPU Deployment (Default)

```bash
docker compose build yolov7-backend
docker compose up -d yolov7-backend
```

### GPU Deployment (`--profile gpu`)

```bash
docker compose --profile gpu build yolov7-backend-gpu
docker compose --profile gpu up -d yolov7-backend-gpu
```

*(If switching between CPU and GPU on the same host, stop the running one first: `docker compose stop yolov7-backend` or `docker compose --profile gpu stop yolov7-backend-gpu`.)*

---

## 6. Verify Health & Run Smoke Test

Wait ~20–30 seconds for model initialization, then check Docker health and `/health` with your Basic Auth credentials:

```bash
# Container health status (CPU example)
docker inspect -f '{{.State.Health.Status}}' label-studio-yolov7-backend

# Authenticated readiness endpoint
curl -fsS -u "${ML_SERVER_BASIC_AUTH_USER}:${ML_SERVER_BASIC_AUTH_PASS}" \
  http://127.0.0.1:9090/health
```

Run a real public-image prediction test via [`scripts/smoke_test.py`](../scripts/smoke_test.py) (uses `https://raw.githubusercontent.com/WongKinYiu/yolov7/main/inference/images/bus.jpg`, which must be permitted by `allowed_origins` in `configs/model.yaml`):

```bash
python3 scripts/smoke_test.py \
  --url http://127.0.0.1:9090 \
  --auth-user "${ML_SERVER_BASIC_AUTH_USER}" \
  --auth-pass "${ML_SERVER_BASIC_AUTH_PASS}" \
  --min-detections 4
```

Expected output:

```text
[HEALTH PASS] status=UP ready=True model_version=yolov7-public-v1 device=cpu fp16=False mapped_classes=5
[PREDICT PASS] image='https://raw.githubusercontent.com/WongKinYiu/yolov7/main/inference/images/bus.jpg' model_version=yolov7-public-v1 regions=5 | Vehicle(0.96), Person(0.95), Person(0.93), Person(0.91), Person(0.77)
```

---

## 7. Connect to Label Studio

Follow [`docs/LABEL_STUDIO_INTEGRATION.md`](./LABEL_STUDIO_INTEGRATION.md) to connect the authenticated HTTPS backend URL inside your Label Studio `1.23.0` project (**Settings → Model → Connect Model**).

For isolated local integration testing without affecting any production Label Studio server, you can launch the bundled development stack (`docker-compose.ls-dev.yml`, **development only**):

```bash
docker compose -f docker-compose.ls-dev.yml up -d
# When finished, remove containers and temporary dev data:
docker compose -f docker-compose.ls-dev.yml --profile gpu down -v
```

---

## 8. Local Host Python Virtual Environment (Optional Development / Testing)

Use this section only when running `pytest`, `pip-audit`, or CLI scripts directly on a developer workstation (not needed on Docker production hosts).

### Linux / macOS Local Virtual Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip "setuptools==84.2.1"
# CPU wheels example (or --index-url https://download.pytorch.org/whl/cu118 for CUDA 11.8):
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
grep -vE '^(torch|torchvision)==.*' requirements.txt > /tmp/req-no-torch.txt
pip install -r /tmp/req-no-torch.txt
python scripts/setup_label_studio_ml.py
python scripts/setup_yolov7.py
python scripts/download_public_weights.py --weights yolov7.pt yolov7-tiny.pt
pip install -r requirements-dev.txt
pytest -v tests/
```

### Windows PowerShell Local Virtual Environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip "setuptools==84.2.1"
# CUDA 11.8 (verified on Driver 537.70) or use .../whl/cpu for CPU-only:
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -c "from pathlib import Path; Path('req_no_torch.txt').write_text('\n'.join(l for l in Path('requirements.txt').read_text().splitlines() if not l.startswith(('torch==','torchvision=='))))"
.\.venv\Scripts\python.exe -m pip install -r req_no_torch.txt
Remove-Item req_no_torch.txt
.\.venv\Scripts\python.exe scripts/setup_label_studio_ml.py
.\.venv\Scripts\python.exe scripts/setup_yolov7.py
.\.venv\Scripts\python.exe scripts/download_public_weights.py --weights yolov7.pt yolov7-tiny.pt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -v tests/
```
