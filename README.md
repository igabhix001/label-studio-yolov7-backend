# Label Studio YOLOv7 ML Backend

A stateless, containerized machine-learning backend integrating the official [WongKinYiu YOLOv7](https://github.com/WongKinYiu/yolov7) object detection implementation with [Label Studio](https://labelstud.io/) `1.23.0` using the official [HumanSignal Label Studio ML Backend SDK](https://github.com/HumanSignal/label-studio-ml-backend).

> **Inference-Only Scope:** This service generates bounding-box **prediction suggestions** for human review inside Label Studio. It intentionally performs **no model training, fine-tuning, dataset management, or automatic final annotation submission** (`fit()` is an explicit no-op).

> **Public vs. Client Obstacle Weights:** Official COCO-pretrained checkpoints (`yolov7.pt`, `yolov7-tiny.pt`) are used for installation, verification, and demonstrations. Generic COCO classes do **not** automatically cover a domain-specific outdoor obstacle labeling policy (such as non-COCO hazards or below-horizon cropping). Once your team places a trusted custom-trained YOLOv7 `.pt` checkpoint in `./models/` and updates the external YAML configuration, the backend loads your custom classes with zero source-code edits.

---

## Architecture

```text
Label Studio Server (1.23.0)
  │  POST /predict (HTTP Basic Auth over TLS proxy)
  ▼
Label Studio ML Backend SDK (_wsgi.py + YOLOv7MLBackend)
  │  Resolves dynamic XML control names & task data field
  ▼
SecureImageLoader (backend/image_loader.py)
  │  - Trusted origin allowlist + DNS IP pinning + no ambient proxy
  │  - In-memory decoding with EXIF orientation & byte/pixel caps
  │  - Label Studio PAT refresh exchange or Legacy Token auth
  │  - Cross-origin auth stripping for S3 presigned URLs
  ▼
YOLOv7Detector (backend/inference.py -> WongKinYiu/yolov7)
  │  - Letterbox preprocessing, eval() + torch.inference_mode(), NMS
  ▼
LabelMapper & Coordinate Validator (backend/label_mapping.py, backend/predictions.py)
  │  - Case-sensitive checkpoint class mapping & Label Studio % box conversion
  ▼
Label Studio Prediction Response (model_version + RectangleLabels regions)
```

---

## Supported Components

- **Label Studio Target:** `1.23.0` (verified on `heartexlabs/label-studio:1.23.0` Community Edition)
- **YOLOv7 Upstream:** `WongKinYiu/yolov7` commit `a207844b1ce82d204ab36d87d496728d3d2348e7`
- **Label Studio ML SDK:** `HumanSignal/label-studio-ml-backend` commit `465409e4dab333ca8976da109120b901ea64b3b5` (`label-studio-sdk 2.1.6`)
- **Python / PyTorch Baseline:** Python `3.11`, `torch==2.7.1`, `torchvision==0.22.1` (`+cpu` default; `+cu118` verified for GPU)

---

## Quick Start (Docker Compose)

> **Single-Service Rule:** The CPU (`yolov7-backend`) and GPU (`yolov7-backend-gpu`) services both listen on host port `9090`. Start **only one** at a time unless you explicitly configure separate `PORT` values.

1. **Download verified public YOLOv7 checkpoints (`yolov7.pt`, `yolov7-tiny.pt`):**

   ```bash
   python3 scripts/download_public_weights.py --weights yolov7.pt yolov7-tiny.pt
   ```

   *(Downloads atomically, verifies SHA-256, and sets `0644` read permissions so non-root container UID/GID `10001` can read public weights on Linux. For private checkpoints, restrict ownership via group `10001` and `chmod 0640`—see [`docs/MODEL_REPLACEMENT.md`](./docs/MODEL_REPLACEMENT.md).)*

2. **Create active configuration and environment files (never commit secrets):**

   ```bash
   cp .env.example .env
   cp configs/model.example.yaml configs/model.yaml
   chmod 600 .env
   ```

   `.env.example` sets `MODEL_CONFIG_FILE=./configs/model.yaml`, matching the active file mounted read-only at `/app/config/model.yaml`. Edit `.env` to set strong credentials for `ML_SERVER_BASIC_AUTH_USER` and `ML_SERVER_BASIC_AUTH_PASS` (mandatory in `docker-compose.yml`), plus `LABEL_STUDIO_URL`, `LABEL_STUDIO_API_KEY`, and your exact approved `IMAGE_ALLOWED_ORIGINS`.

3. **Build and start either the CPU or GPU service:**

   ```bash
   # CPU deployment (default)
   docker compose build yolov7-backend
   docker compose up -d yolov7-backend

   # OR GPU deployment (NVIDIA Container Toolkit required; defaults to cu118)
   docker compose --profile gpu build yolov7-backend-gpu
   docker compose --profile gpu up -d yolov7-backend-gpu
   ```

4. **Verify health and run the public-image smoke test (CPU or GPU):**

   ```bash
   # Wait ~20-30s for weights to load, then verify container readiness without putting passwords in CLI args:
   # CPU:
   docker inspect -f '{{.State.Health.Status}}' label-studio-yolov7-backend
   docker exec label-studio-yolov7-backend python -m backend.healthcheck

   # OR GPU:
   docker inspect -f '{{.State.Health.Status}}' label-studio-yolov7-backend-gpu
   docker exec label-studio-yolov7-backend-gpu python -m backend.healthcheck

   # Run public-image prediction smoke test using host python3 (zero external pip deps) + .env credentials:
   python3 scripts/smoke_test.py --env-file .env --url http://127.0.0.1:9090 --min-detections 4
   ```

> `docker-compose.yml` binds `127.0.0.1:9090` by default (`BIND_ADDRESS=127.0.0.1`) so the service is exposed only behind an HTTPS reverse proxy or private VPC load balancer. Use [`docker-compose.ls-dev.yml`](./docker-compose.ls-dev.yml) only for isolated local development alongside Label Studio `1.23.0`.

---

## Configuration Overview

Inference parameters, weight selection, and Label Studio class mappings live in an externally mounted YAML file (`configs/model.yaml` mounted read-only at `/app/config/model.yaml`):

- **Model settings (`model`):** `weights`, `version`, `device` (`auto`, `cpu`, `cuda:0`), `image_size`, `confidence_threshold`, `iou_threshold`, `max_detections`, `use_fp16`.
- **Class mapping (`label_mapping`):** Case-sensitive map from checkpoint class name to Label Studio `<Label value="..."/>` name (supports many-to-one mapping; unmapped classes are ignored).
- **Image retrieval (`image_retrieval`):** `timeout_seconds`, `max_image_bytes`, `max_image_pixels`, and `allowed_origins`.

Secrets (`ML_SERVER_BASIC_AUTH_USER`, `ML_SERVER_BASIC_AUTH_PASS`, `LABEL_STUDIO_API_KEY`) must be provided strictly through environment variables and are rejected if placed inside YAML.

---

## Repository Structure

```text
label-studio-yolov7-backend/
├── model.py                         # LabelStudioMLBase adapter and process singleton runtime
├── _wsgi.py                         # Gunicorn/Flask WSGI entrypoint with readiness /health & error redaction
├── backend/
│   ├── config.py                    # YAML + env configuration validation
│   ├── healthcheck.py               # Basic-Auth-aware Docker HEALTHCHECK probe
│   ├── image_loader.py              # SSRF-hardened, DNS-pinned, ephemeral image loader
│   ├── inference.py                 # Reusable WongKinYiu YOLOv7 detector wrapper
│   ├── label_mapping.py             # Checkpoint-validated case-sensitive class mapper
│   └── predictions.py               # Coordinate validation & Label Studio % conversion
├── configs/
│   └── model.example.yaml           # Example YAML model and origin template
├── licenses/                        # Verbatim upstream GPL-3.0 and Apache-2.0 license texts
├── models/                          # Operator-mounted checkpoint directory (weights excluded from Git)
├── patches/                         # Minimal reproducible patches applied to pinned upstream clones
├── scripts/
│   ├── download_public_weights.py   # Atomic SHA-256 verified public checkpoint downloader
│   ├── setup_label_studio_ml.py     # Installs pinned label-studio-ml with semver security patch
│   ├── setup_yolov7.py              # Clones pinned WongKinYiu/yolov7 checkout & applies patch
│   ├── smoke_test.py                # CLI /health + /predict validation script
│   └── verify_milestone1.py         # Direct inference check across sample images
├── tests/                           # Pytest automated regression & security suite
├── docs/                            # Operational guides, test report, and milestone evidence
├── Dockerfile                       # Hardened non-root multi-stage-friendly image build
├── docker-compose.yml               # Production-hardened CPU/GPU service definitions
├── docker-compose.ls-dev.yml        # Development-only isolated Label Studio 1.23.0 + backend stack
├── .env.example                     # Non-secret environment template
├── THIRD_PARTY_NOTICES.md           # Upstream notices, patch summaries, and media attributions
└── README.md
```

---

## Detailed Documentation

- [`docs/INSTALLATION.md`](./docs/INSTALLATION.md) — Prerequisites, container builds, CPU/GPU setup, local Windows dev venv notes, and smoke tests
- [`docs/CONFIGURATION.md`](./docs/CONFIGURATION.md) — Complete schema reference for YAML fields and environment variables
- [`docs/AWS_DEPLOYMENT.md`](./docs/AWS_DEPLOYMENT.md) — Portable AWS deployment architecture, cross-cloud Cloud Run ↔ AWS connectivity, EC2 provisional walkthrough, and pending hosting inputs
- [`docs/LABEL_STUDIO_INTEGRATION.md`](./docs/LABEL_STUDIO_INTEGRATION.md) — Connecting Label Studio `1.23.0`, retrieving predictions, and manual review/submission workflow
- [`docs/MODEL_REPLACEMENT.md`](./docs/MODEL_REPLACEMENT.md) — Installing custom YOLOv7 `.pt` checkpoints, updating `label_mapping`, caching behavior, and rollback
- [`docs/TROUBLESHOOTING.md`](./docs/TROUBLESHOOTING.md) — Diagnostic commands and fixes for common build, CUDA, auth, image retrieval, and caching issues
- [`docs/TEST_REPORT.md`](./docs/TEST_REPORT.md) — Consolidated automated, Docker CPU/GPU, browser integration, security audit, and pending production checks

---

## Known Limitations & Security Notices

1. **Inference Only:** `/train` webhooks (`fit()`) return an explicit ignored payload; model training and fine-tuning are excluded.
2. **Legacy Checkpoint Trust:** Original YOLOv7 `.pt` checkpoints use Python pickle serialization loaded via `weights_only=False` strictly on operator-approved local files inside `ALLOWED_MODEL_DIRS`. Never place untrusted third-party `.pt` files in `./models/`.
3. **PyTorch Runtime Pin (`2.7.1`):** Retained as default baseline for CUDA `11.8` (`+cu118`) compatibility on older NVIDIA drivers (`537.70`). Independent OSV review shows advisories in `torch<=2.12.0` (`torch>=2.13.0` has zero listed OSV advisories as of testing); teams deploying on CPU-only AWS hosts or modern CUDA drivers should validate `TORCH_VERSION` upgrades via build-args. See [`docs/TEST_REPORT.md`](./docs/TEST_REPORT.md).
4. **Licensing:** In-process execution imports `WongKinYiu/yolov7` (`GPL-3.0`). See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) regarding GPL-3.0 obligations and top-level license escalation.
5. **AWS Production Validation Pending:** Real AWS hosting target, production S3 presigning against private buckets, cross-cloud TLS ingress from Cloud Run, and private client `best.pt` validation remain client-side production steps.
