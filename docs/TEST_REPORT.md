# Consolidated Test & Release Verification Report

> **Important Scope Statements:**
> - **No Private Dataset Accuracy Benchmarking:** All testing used public YOLOv7 sample images, Wikimedia Commons outdoor photographs, and synthetic test frames. Detection accuracy has **not** been benchmarked against the client's confidential dataset. Reported prediction confidence values represent raw YOLOv7 detection confidences, not validated production accuracy.
> - **Mocked vs. Live Dependencies:** Real AWS S3 buckets, Cloud Run Label Studio servers, and private client `.pt` checkpoints were intentionally **not** accessed. S3 presigned redirects (`s3://...`) and client custom 1-class weights are verified through explicitly marked local mocks/synthetic fixtures.
> - **Pending Production Validation:** AWS host deployment, cross-cloud HTTPS ingress, private S3 retrieval, and private `best.pt` evaluation remain pending client-side validation (see Section 8).

---

## 1. Tested Environments & Software Inventory

### Test Host & Container Runtime
- **Workstation OS:** Microsoft Windows 11 Pro (`10.0.26300`, 64-bit)
- **CPU / RAM:** AMD Ryzen 5 6600H (6 cores / 12 logical processors), 16 GB system RAM
- **GPU & Driver:** NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM), NVIDIA Driver `537.70`
- **Container Engine:** `Docker version 29.8.2`, `Docker Compose version v5.6.0` (Linux containers on `python:3.11-slim`)

### Pinned Upstream Revisions & Public Weights
- **WongKinYiu/yolov7:** commit `a207844b1ce82d204ab36d87d496728d3d2348e7` (+ minimal patch [`patches/yolov7_torch26_weights_only.patch`](../patches/yolov7_torch26_weights_only.patch))
- **HumanSignal/label-studio-ml-backend:** commit `465409e4dab333ca8976da109120b901ea64b3b5` (`label-studio-ml 2.0.1.dev0`, `label-studio-sdk 2.1.6`) (+ minimal metadata patch [`patches/label_studio_ml_semver.patch`](../patches/label_studio_ml_semver.patch))
- **Label Studio Target Tested:** `heartexlabs/label-studio:1.23.0` (`release: "1.23.0"`, `edition: "Community"`)
- **Public Checkpoints Used (`scripts/download_public_weights.py`):**
  - `yolov7.pt`: `75,587,165` bytes (`sha256=d1ac3c74eb96a3eec77949c0f37a06bc272756606ff011d9353f7abff4e0c71d`)
  - `yolov7-tiny.pt`: `12,639,769` bytes (`sha256=0fa1423606133c06362ec716029dade1169d5631e83195b75d8efa66d2ee0b77`)

### Key Python Packages (`Python 3.11`)
- Host `.venv` (`cu118`): `torch==2.7.1+cu118`, `torchvision==0.22.1+cu118`, `numpy==2.2.6`, `opencv-python-headless==4.12.0.88`, `pillow==13.0.0`, `PyYAML==6.0.4`, `Flask==3.1.3`, `gunicorn==27.0.1`, `requests==2.34.2`, `label-studio-sdk==2.1.6`, `semver==3.2.1`, `setuptools==84.2.1`
- Release CPU Docker image (`label-studio-yolov7-backend:cpu`, `2.47 GB`): `torch==2.7.1+cpu`, `torchvision==0.22.1+cpu`, all pinned runtime libraries (`pip check` = zero errors)
- Evaluated Patched CPU Docker image (`label-studio-yolov7-backend:cpu-eval`, `2.63 GB`, non-default build-arg test): `torch==2.15.0+cpu`, `torchvision==0.29.1+cpu`, `numpy==2.2.6`, `label-studio-ml==2.0.1.dev0` (`pip check` = zero errors)
- Release GPU Docker image (`label-studio-yolov7-backend:cu118`, `10.0 GB`): `torch==2.7.1+cu118`, `torchvision==0.22.1+cu118`, all pinned runtime libraries (`pip check` = zero errors)

---

## 2. Automated Test Suite Results (`pytest`)

Executed after final handoff release corrections (`.\.venv\Scripts\python.exe -m pytest -v tests/`):

- **Outcome:** **62 passed, 0 failed, 0 skipped** (`101.57s`)

| Test Module | Cases | What Was Verified | Status |
|---|---:|---|---|
| `tests/test_config.py` | 15 | Valid YAML + env origin merge; rejection of invalid image sizes, thresholds, max detections, CPU+FP16, remote checkpoint URLs, missing weights outside `ALLOWED_MODEL_DIRS`, embedded YAML secrets, empty mappings | **PASS** |
| `tests/test_download_weights.py` | 3 | Atomic `.part` download, POSIX `0o644` permissions (`mkstemp` `0o600` override check), SHA-256 verification, cleanup on hash/HTTP failure, preservation of existing valid weights | **PASS** |
| `tests/test_image_loader.py` | 11 | URL query sanitization; credential stripping across S3 redirects and unrelated same-origin `/api/` paths; Label Studio PAT refresh exchange & retry; SSRF blocking (`file://`, metadata `169.254.169.254`, private DNS); timeout/size/pixel/decode guards; proxy-env bypass immunity; implicit-port (`80`/`443`) & explicit-port DNS IP pinning (`HTTPSConnectionPool` + TCP sockets); validated multi-IP connect failover & mixed private DNS rejection | **PASS** |
| `tests/test_inference_m1.py` | 15 | Side-effect-free device resolution; CPU FP32 (`yolov7.pt`, `yolov7-tiny.pt`) and CUDA FP32/FP16 inference; CPU FP16 rejection; upstream `detect.py` coordinate/IoU/confidence parity (`bus.jpg`, `horses.jpg`); EXIF orientation preservation; blank 0-detection & invalid checkpoint errors | **PASS** |
| `tests/test_label_mapping.py` | 3 | Many-to-one mapping, unmapped class omission, synthetic non-COCO checkpoint metadata, case-sensitive target validation | **PASS** |
| `tests/test_predictions.py` | 8 | Landscape, portrait, square pixel-to-percentage conversion; rejection of non-finite/out-of-bounds/zero-area boxes; empty vs mapped result envelopes | **PASS** |
| `tests/test_service_m2.py` | 7 | 503 uninitialized readiness, missing checkpoint startup failure, runtime model swap & rollback, threshold tuning (`conf`, `iou`), synthetic single-class non-COCO prediction, invalid XML rejection, Basic Auth enforcement (`REQUIRE_BASIC_AUTH=true`), `backend.healthcheck`, HTTP 500 traceback/secret suppression, stdlib `scripts/smoke_test.py` (`--env-file`, `--health-only`, `Person`/`Vehicle` defaults) | **PASS** |

---

## 3. Clean Isolated Installation, Linux Permission & CPU/GPU Smoke Results

Executed from a fresh temporary isolated checkout (`ls_yolov7_handoff_*`), with host helper scripts running inside bare `python:3.11-slim` (`assert find_spec("requests") is None`, zero host pip packages) and `configs/model.yaml` / `.env` created per `INSTALLATION.md`:

| Check | Command / Scenario | Observed Result | Status |
|---|---|---|---|
| Bare Linux public weights download & POSIX permissions | `python:3.11-slim` (`requests` absent, Linux `umask 0o077`) + `scripts/download_public_weights.py` | `yolov7.pt` & `yolov7-tiny.pt` SHA-256 verified; real Linux `stat` confirmed `0o644` readable by container `UID/GID 10001`; `0o600` (`root:root`) reproduced `PermissionError`; least-privilege private `root:10001` (`0750` dir / `0640` file) readable by `10001` and blocked (`PermissionError`) for `nobody` | **PASS** |
| Container checkpoint inspection (no host PyTorch) | `docker run --rm --read-only ... -e PYTHONPATH=/opt/yolov7 ... torch.load('/models/yolov7-tiny.pt', ...)` | `CHECKPOINT_NAMES_COUNT: 80 SAMPLE: ['person', 'bicycle', 'car', 'motorcycle', 'airplane']` | **PASS** |
| Clean CPU Docker build & `REQUIRE_BASIC_AUTH=true` refusal | `docker compose build yolov7-backend` & empty-auth startup check | Secret-free build succeeded; empty Basic Auth under `REQUIRE_BASIC_AUTH=true` exited `1` (`ConfigError`) | **PASS** |
| Active `configs/model.yaml` + `/health` + bare-Python HTTPS smoke | `docker compose up -d yolov7-backend` + `docker exec ... backend.healthcheck` + `smoke_test.py --env-file .env --min-detections 4` | Container `healthy`; `/health` exit `0`; `smoke_test.py` returned `model_version=yolov7-public-v1`, `regions=5` (`Vehicle(0.96), Person(0.95)...`) via HTTPS `bus.jpg` (multi-IP failover bypassed blocked CDN IP) | **PASS** |
| Config-only edit & replacement (`configs/model.yaml`) | Changed `configs/model.yaml` (`yolov7-tiny.pt` / `yolov7-tiny-cfg-edit`) + `--force-recreate` | `smoke_test.py` reported `model_version=yolov7-tiny-cfg-edit`, `regions=5` (`Person(0.91), Vehicle(0.90)...`) | **PASS** |
| Config-only rollback (`configs/model.yaml`) | Restored `configs/model.yaml` (`yolov7.pt` / `yolov7-public-v1-rollback`) + `--force-recreate` | `smoke_test.py` reported `model_version=yolov7-public-v1-rollback`, `regions=5` | **PASS** |
| GPU Docker smoke (`cuda:0`, `cu118`) + index override config check | `docker compose --profile gpu up -d yolov7-backend-gpu` + `smoke_test.py --env-file .env`; `TORCH_INDEX_URL=...cu126 docker compose --profile gpu config` | Container `healthy`; `device=cuda:0`, `regions=5`; Compose `TORCH_INDEX_URL` overrode GPU build args cleanly | **PASS** |
| Patched CPU runtime evaluation (`torch==2.15.0+cpu`, `torchvision==0.29.1+cpu`) | Built `cpu-eval` with `--build-arg TORCH_VERSION=2.15.0 --build-arg TORCHVISION_VERSION=0.29.1` | `pip check` clean; `pip-audit` clean on PyPI deps; `0` OSV advisories on `2.15.0`/`0.29.1`; WSGI `/health`=`200` (`ready=True`), `yolov7.pt` inference=`200` (`regions=5`) | **PASS (Evaluated)** |
| Isolated Label Studio `1.23.0` end-to-end smoke | `docker-compose.ls-dev.yml` + `POST /api/ml/` + native Data Manager `retrieve_tasks_predictions` | `state=CO`, `model_version=yolov7-public-v1`, `detections=5`, `score=0.9036` | **PASS** |

Benchmark timing range measured locally via `scripts/verify_milestone1.py` (`torch==2.7.1+cu118`, 6 official YOLOv7 images):
- `yolov7.pt`: CPU FP32 `314.3–407.4 ms`, CUDA FP32 `54.7–68.1 ms`, CUDA FP16 `71.3–80.4 ms`.
- `yolov7-tiny.pt`: CPU FP32 `61.9–91.3 ms`, CUDA FP32 `37.3–44.1 ms`, CUDA FP16 `47.2–52.1 ms`.

---

## 4. Native Label Studio 1.23.0 Integration, Browser UI & Obstacle Pre-Labeling

Verified end-to-end against `heartexlabs/label-studio:1.23.0` (`Community`) in Chromium UI (`--read-only`, non-root `uid=10001(appuser)`, zero persisted images in `/tmp`, zero secret leaks in logs):

- **Connection & Dynamic XML:** Connected CPU (`http://yolov7-backend:9090`) across Projects 1, 2, and 3 and GPU (`http://yolov7-backend-gpu:9090`) on Project 1 with Basic Auth enabled and **"Start model training on annotation submission"** OFF. Verified alternate control/field names (`frame_view`, `det_boxes`, `$photo_url`).
- **Geometry, Orientation, Multi-Task & Blank Handling:** Verified portrait (`810x1080`), landscape (`1280x720`), square (`1080x1080`), EXIF-Orientation-6 upright alignment (`810x1080`), blank dark image (`0` detections), unmapped-only `horses.jpg` (`0` detections), and multi-task ordering (`[3, 0, 5]`, widths `[1280, 0, 810]`).
- **UI Model Replacement & Caching Behavior:** Demonstrated `yolov7-public-v1` → `yolov7-tiny-v2` → rollback → `yolov7-gpu-v1` (`71.00%` on Task 2 `zidane.jpg`) and config-only thresholds (`conf=0.85`, `iou=0.05`). Confirmed Label Studio skips already-predicted tasks matching the active `model_version` unless a new version string is assigned or old predictions are removed.
- **Human Annotation Preservation & Review Workflow:**
  - Task 8 pre-existing human annotation (`Annotation id=1`) remained intact when retrieving fresh predictions.
  - Project 1 Task 1 (`bus.jpg`): resized box, deleted suggestion, changed class label, added manual box, submitted, and reopened (`predictions` preserved separately from saved human annotation).
  - **Public Outdoor Obstacle Pre-Labeling Demo (Project 3):** Tested 6 public Wikimedia outdoor lawn scenes + 1 synthetic clean-turf negative frame mapped to single-class `obstacle` (`yolov7-obstacle-prelabel-v1`, zero custom domain code added). Demonstrated real COCO strengths/gaps (benches/picnic tables detected cleanly; trees/stumps/hedges absent from COCO; cropped soccer ball missed) and manually consolidated duplicate predictions + added below-horizon tree-trunk, bollard, and stump boxes on `person_lawn.jpg` before submitting (`Annotation id=3`, 8 final regions, original 6-region prediction retained).

### Representative Sanitized UI Evidence

| Scenario | Screenshot |
|---|---|
| Connected backend (Basic Auth, training trigger OFF) | ![Backend connected](./assets/m3/01_ml_backend_connected.png) |
| Uploaded portrait predictions (`yolov7-public-v1`) | ![Portrait detections](./assets/m3/02_predictions_portrait_bus.png) |
| EXIF Orientation 6 upright coordinate alignment | ![EXIF orientation 6](./assets/m3/05_predictions_exif_bus.png) |
| Reviewed, edited & submitted human annotation | ![Edited submitted annotation](./assets/m3/06_human_edited_submitted_annotation.png) |
| Outdoor lawn obstacle pre-labels → manual below-horizon review | ![Before review](./assets/m3/10_obstacle_lawn_prelabel.png) ![After review](./assets/m3/11_obstacle_lawn_corrected.png) |
| GPU container predictions (`yolov7-gpu-v1` alongside CPU/tiny/conf) | ![GPU predictions](./assets/m3/12_gpu_backend_predictions.png) |

---

## 5. Authentication & Mocked Storage / Failure Handling

| Case | Test Mode | Outcome |
|---|---|---|
| Label Studio `1.23.0` JWT PAT refresh exchange (`/api/token/refresh/`) | **Live LS 1.23.0** | Loaded `/data/upload/...` relative & absolute media URLs cleanly; arbitrary same-origin `/api/` paths received no `Authorization` |
| Label Studio Legacy Token (`legacy_api_tokens_enabled` off vs on) | **Live LS 1.23.0** | Rejected (`HTTP 401`) when disabled by default; succeeded `(1080, 810, 3)` when enabled; invalid tokens failed cleanly |
| Missing ref, untrusted origin, nonexistent media, invalid XML target | **Live Docker `/predict`** | Sanitized `HTTP 500` JSON without stack traces (never coerced to empty `result: []`) |
| `s3://...` presign redirect, expired presigned (`403`), corrupt payload, `1.0s` timeout | **MOCKED** local HTTP server | Auth header stripped (`None`) on S3 hop; `403` / corrupt / timeout raised typed errors with signed query strings redacted |
| Custom 1-class `obstacle` `.pt` weights (`best.pt` equivalent) | **Synthetic `.pt` fixture** (`test_service_m2.py`) | Loaded `obstacle` class metadata dynamically, ran `/predict`, returned `obstacle` prediction |

---

## 6. Dependency Security Audit & Residual Risk Assessment

### Automated Audit Results (`pip-audit`)

Run inside both rebuilt release Docker images (`label-studio-yolov7-backend:cpu` and `label-studio-yolov7-backend:cu118`) and local `.venv`:

- **PyPI-audited dependencies:** **`No known vulnerabilities found`** (`semver` upgraded from `3.0.4` → `3.2.1` via [`patches/label_studio_ml_semver.patch`](../patches/label_studio_ml_semver.patch), eliminating `CVE-2026-140095`; `setuptools` upgraded `79.0.1` → `84.2.1`, eliminating `PYSEC-2026-3447` / `CVE-2026-59890` and `GHSA-xmj3-9gf7-h52w`).
- **Explicitly Skipped Packages by `pip-audit` (Non-PyPI sources — NOT assumed vulnerability-free):**
  1. `label-studio-ml (2.0.1.dev0)` — installed from pinned commit `465409e4dab333ca8976da109120b901ea64b3b5`.
  2. `torch (2.7.1+cpu` / `2.7.1+cu118)` and `torchvision (0.22.1+cpu` / `0.22.1+cu118)` — local `+cpu`/`+cu118` index wheel tags skipped by PyPI audit.

### Independent OSV Advisory Assessment for Skipped PyTorch Wheels

Checking standard PyPI versions directly against `https://api.osv.dev/v1/query` during release review:

- **`torchvision 0.22.1`:** `0` OSV advisories found.
- **`torch 2.7.1`:** Preserved as default verified baseline because `2.7.1` is the final PyTorch release published on the official CUDA `11.8` (`+cu118`) wheel index compatible with local NVIDIA Driver `537.70`. OSV lists **11 advisories** against `torch==2.7.1` (`CVE-2026-24747` on untrusted `weights_only=True` checkpoints, `CVE-2025-3730`, `CVE-2025-3001`, `CVE-2025-3000`, `CVE-2025-2999`, `CVE-2025-55551`, `CVE-2025-55552`, `CVE-2025-55554`, `CVE-2026-4538`), whereas `torch>=2.13.0` (`2.13.0`, `2.14.0`, `2.15.0`) reports **0 OSV advisories**.
- **Operational Mitigations Active Today:** `model.weights` accepts only operator-mounted local files inside `ALLOWED_MODEL_DIRS` (zero untrusted uploads or remote checkpoint URLs), backend `/predict` invokes forward inference only (no `torch.jit.script`, `lstm_cell`, or `unpack_sequence` on untrusted inputs), and Basic Auth + TLS reverse proxy + non-root `read_only: true` containerization restrict runtime attack surface.
- **Recommended AWS Action:** Once your target AWS compute service is confirmed (CPU-only instances or GPU instances with current AWS NVIDIA drivers `>=560+`), evaluate bumping `TORCH_VERSION` / `TORCHVISION_VERSION` build-args to PyTorch `>=2.13` + compatible `torchvision` against the exact target AWS host and re-run `pip check` and `smoke_test.py`. Notice **`torch==2.15.0+cpu` + `torchvision==0.29.1+cpu`** (`2.63 GB` image) was independently built and runtime-verified during final handoff review (`pip check` clean, `pip-audit` clean for PyPI deps, `0` OSV advisories on `2.15.0`/`0.29.1`, WSGI `/health` `200`, `yolov7.pt` inference returning `5` regions). Neither the baseline `2.7.1` image nor `2.15.0+cpu` is claimed vulnerability-free because non-PyPI components (`label-studio-ml`) are skipped by automated PyPI scanners.

---

## 7. Known Limitations

1. Inference-only backend (`/train` webhook ignored intentionally).
2. Legacy pickled YOLOv7 `.pt` checkpoints (`weights_only=False`) require trusted checkpoint provenance inside `/models`.
3. Public COCO weights (`yolov7.pt`) do not capture domain-specific non-COCO obstacles or below-horizon cropping rules without custom weights + human review.
4. Combined binaries/containers incorporate `GPL-3.0` (`WongKinYiu/yolov7`); top-level repository licensing remains pending client authorization (see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)).

---

## 8. Remaining Production-Only Checks & Client Acceptance Checklist

The following items require client internal infrastructure/credentials and remain **NOT TESTED** by the contractor:

- [ ] Confirm final AWS hosting target (EC2 vs. ECS), CPU/GPU sizing, and optional Cloud Run static egress IP (Cloud NAT) firewall rules.
- [ ] Start backend container (`docker compose up -d yolov7-backend` or `--profile gpu up -d yolov7-backend-gpu`) behind HTTPS termination with `REQUIRE_BASIC_AUTH=true`.
- [ ] Inject production `LABEL_STUDIO_URL`, `LABEL_STUDIO_API_KEY`, `IMAGE_ALLOWED_ORIGINS` (private S3 bucket origin), and `ML_SERVER_BASIC_AUTH_*` via AWS Secrets Manager / SSM / hardened host `.env`.
- [ ] Confirm live HTTPS connectivity and Basic Auth connection from production Google Cloud Run Label Studio Server to AWS backend (`Settings → Model → Connected`).
- [ ] Run initial public-image smoke test (`scripts/smoke_test.py`) against the AWS HTTPS endpoint.
- [ ] Mount trusted custom private YOLOv7 checkpoint (`/models/best.pt`), update `configs/model.yaml` (`version: obstacle-v1`, `label_mapping: { obstacle: obstacle }`), restart backend, and confirm `/health`.
- [ ] Retrieve predictions on internally approved private images via Label Studio, verify bounding-box coordinates and `obstacle` mapping, test human edit + submit, and confirm completed annotations remain intact.
- [ ] Verify rollback procedure (`configs/model.yaml` revert + distinct rollback `model.version` + restart) internally.
