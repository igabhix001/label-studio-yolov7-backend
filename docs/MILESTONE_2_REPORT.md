# Milestone 2 Completion Report — Milestone 1 Corrections & Configurable Inference Backend

**Tested Implementation Commit SHA:** `c8ea57d06796e9a31a0798574d81ec0b9bfef403` (`main`)

---

## 1. Milestone 1 Review Corrections & Status

| Item | Resolution | Status |
| --- | --- | :---: |
| **A1. PyTorch CVE-2025-32434 (`GHSA-53q9-r3pm-6pq6`)** | Upgraded from `torch==2.5.1` / `torchvision==0.20.1` to `torch==2.7.1` / `torchvision==0.22.1` (`+cu118` for CUDA 11.8 on host Driver `537.70`; `+cpu` default in CPU Docker). Tested `torch==2.14.1+cu126` first, which failed CUDA execution on Driver `537.70` (`cudaErrorDevicesUnavailable`). Controlled loader restricts `weights_only=False` strictly to validated local checkpoint paths without global bypasses. | **DONE** |
| **A2. Strengthen Coordinate Parity Testing** | Extended upstream `detect.py` parity test (`tests/test_inference_m1.py::test_matches_upstream_detect_py_parity`) to run across non-square portrait (`bus.jpg`, `810x1080`) and landscape (`horses.jpg`, `773x512`) images, matching detections by `(class_id, highest IoU)` and verifying coordinate difference `<= 1.0 px`, rounded IoU `>= 0.99`, raw IoU `>= 0.90`, and confidence tolerance `<= 1e-3`. | **DONE** |
| **A3. Atomic Checkpoint Verification** | Updated `scripts/download_public_weights.py` to download to `tempfile.mkstemp(..., dir=models_dir)`, fsync, verify SHA-256 on the temporary file **before** calling `os.replace(temp_path, dest)`, clean temporary files on error, and preserve any existing valid checkpoint. Added 3 tests in `tests/test_download_weights.py`. | **DONE** |
| **A4. Repository Hygiene** | Hardened `.gitignore` and added `.dockerignore` to exclude private weights, `.part`/`.tmp` partial downloads, `.env*` secrets, `*credentials*`/`*secret*`, local client reference files (`conversation.md`, `MAIN_LabelStudio AI Backend Milestones.md`, `Labeling & Training Documentation.pdf`), `datasets/`, `data/`, runtime caches, `logs/`, `tests/`, and `docs/` from Docker context/VCS. Preserved `THIRD_PARTY_NOTICES.md` and `/opt/yolov7/LICENSE.md`. | **DONE** |
| **A5. Regression Validation** | Re-ran full `pytest` suite (`55 passed`) and `scripts/verify_milestone1.py` across CPU FP32, CUDA FP32, and CUDA FP16 for both `yolov7.pt` and `yolov7-tiny.pt` on `torch==2.7.1+cu118`. | **DONE** |

---

## 2. Files Created & Modified

### Created
- `.dockerignore`
- `.env.example`
- `Dockerfile`
- `docker-compose.yml`
- `configs/model.example.yaml`
- `patches/yolov7_torch26_weights_only.patch`
- `backend/config.py`
- `backend/label_mapping.py`
- `backend/predictions.py`
- `backend/image_loader.py`
- `model.py`
- `_wsgi.py`
- `tests/test_config.py`
- `tests/test_download_weights.py`
- `tests/test_image_loader.py`
- `tests/test_label_mapping.py`
- `tests/test_predictions.py`
- `tests/test_service_m2.py`
- `docs/MILESTONE_2_REPORT.md`

### Modified
- `.gitignore`
- `THIRD_PARTY_NOTICES.md`
- `backend/inference.py`
- `scripts/download_public_weights.py`
- `scripts/setup_yolov7.py`
- `requirements.txt`
- `requirements-dev.txt`
- `tests/test_inference_m1.py`

---

## 3. Updated Repository Structure

```text
label-studio-yolov7-backend/
├── model.py
├── _wsgi.py
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── .dockerignore
├── .env.example
├── .gitignore
├── THIRD_PARTY_NOTICES.md
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── image_loader.py
│   ├── inference.py
│   ├── label_mapping.py
│   └── predictions.py
├── configs/
│   └── model.example.yaml
├── docs/
│   ├── MILESTONE_1_REPORT.md
│   └── MILESTONE_2_REPORT.md
├── models/
│   └── .gitkeep
├── patches/
│   └── yolov7_torch26_weights_only.patch
├── scripts/
│   ├── download_public_weights.py
│   ├── setup_yolov7.py
│   └── verify_milestone1.py
└── tests/
    ├── test_config.py
    ├── test_download_weights.py
    ├── test_image_loader.py
    ├── test_inference_m1.py
    ├── test_label_mapping.py
    ├── test_predictions.py
    └── test_service_m2.py
```

---

## 4. Dependency Versions & Security Audit Findings

### Core Pinned Runtime Dependencies (`requirements.txt`)
- `torch==2.7.1` (`+cu118` locally / GPU Docker; `+cpu` default CPU Docker)
- `torchvision==0.22.1` (`+cu118` / `+cpu`)
- `filelock==4.5.0`, `sympy==1.14.0`
- `numpy==2.2.6`, `opencv-python-headless==4.12.0.88`, `pillow==13.0.0`, `PyYAML==6.0.4`
- `scipy==1.17.1`, `pandas==2.3.3`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `tqdm==4.70.1`, `requests==2.34.2`
- `label-studio-ml @ git+https://github.com/HumanSignal/label-studio-ml-backend.git@465409e4dab333ca8976da109120b901ea64b3b5`
- `label-studio-sdk==2.1.6`, `Flask==3.1.3`, `gunicorn==27.0.1`, `semver==3.0.4`, `colorama==0.4.6`

### Security Audit (`pip-audit`) & Compatibility Findings

1. **`filelock` upgrade (`4.2.4` → `4.5.0`):** Resolved 30 reported `filelock` CVEs (`CVE-2026-144333`..`CVE-2026-144405`).
2. **`torch` upgrade (`2.5.1` → `2.7.1`):**
   - **Resolved:** `CVE-2025-32434` (`GHSA-53q9-r3pm-6pq6`, fixed in `>= 2.6.0`), `CVE-2025-3730`, and `2.7.0` Inductor buffer/DoS CVEs.
   - **Driver compatibility test:** Evaluated `torch==2.14.1+cu126` (`torchvision==0.29.1+cu126`) on the host RTX 3050 (`NVIDIA Driver 537.70`, driver CUDA `12.2`). `torch.cuda.is_available()` returned `True`, but CUDA execution raised `torch.AcceleratorError: CUDA error: CUDA-capable device(s) is/are busy or unavailable (cudaErrorDevicesUnavailable)`. Therefore, `torch==2.7.1+cu118` is the highest CUDA-compatible PyTorch release for Driver `537.70` without upgrading the host driver.
   - **Documented residual advisories:**
     - `CVE-2026-24747` (`weights_only=True` unpickler RCE in `torch < 2.10.0`): Legacy YOLOv7 `.pt` checkpoints store pickled `models.yolo.Model` graphs and already require explicit `weights_only=False`; this call is strictly isolated to `YOLOv7Detector._load_model` for operator-mounted local checkpoints under `ALLOWED_MODEL_DIRS` (never user-supplied or remote URLs). For AWS CPU-only hosts or GPU hosts with NVIDIA Driver `>= 560`, `TORCH_VERSION` / `TORCHVISION_VERSION` build args can optionally target `2.14.1` / `0.29.1` (`cpu` or `cu126`) after validation.
     - `CVE-2026-137507` (`torchvision < 0.29.2` `_extract_tar()` path traversal): Not reachable in this service; dataset/tar extraction utilities are never invoked.
3. **`semver==3.0.4` (`CVE-2026-140095`, ReDoS in `Version.parse` + `bump_build`, fixed in `3.1.3`):**
   - `pip-audit` output on final `.venv`:
     ```text
     Found 1 known vulnerability in 1 package
     Name   Version ID              Fix Versions
     ------ ------- --------------- ------------
     semver 3.0.4   CVE-2026-140095 3.1.3

     Name            Skip Reason
     --------------- -----------------------------------------------------------------------------------
     label-studio-ml Dependency not found on PyPI and could not be audited: label-studio-ml (2.0.1.dev0)
     torch           Dependency not found on PyPI and could not be audited: torch (2.7.1+cu118)
     torchvision     Dependency not found on PyPI and could not be audited: torchvision (0.22.1+cu118)
     ```
   - **Exact blocker:** Upgrading `semver` to `3.2.1` triggered a `pip check` conflict (`label-studio-ml 2.0.1.dev0 requires semver~=3.0.2, but you have semver 3.2.1`). Risk is mitigated because `semver` is only used by `label-studio-ml` on operator-configured `model_version` strings and never calls `bump_build()` on untrusted input.

---

## 5. Upstream Modifications

- **Patch file:** `patches/yolov7_torch26_weights_only.patch` (applied reproducibly by `scripts/setup_yolov7.py` on `WongKinYiu/yolov7` commit `a207844b1ce82d204ab36d87d496728d3d2348e7`):
  ```diff
  --- a/models/experimental.py
  +++ b/models/experimental.py
  @@ -249,7 +249,7 @@ def attempt_load(weights, map_location=None):
       model = Ensemble()
       for w in weights if isinstance(weights, list) else [weights]:
           attempt_download(w)
  -        ckpt = torch.load(w, map_location=map_location)  # load
  +        ckpt = torch.load(w, map_location=map_location, weights_only=False)  # load trusted checkpoint
           model.append(ckpt['ema' if ckpt.get('ema') else 'model'].float().fuse().eval())  # FP32 model
  ```
- **Purpose:** Allows upstream `detect.py` parity verification under PyTorch `2.7.1` without global `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`. Production inference uses `YOLOv7Detector._load_model` directly in `backend/inference.py` with explicit `weights_only=False` strictly on validated local paths.
- **Upstream SDK caching inspection (`label_studio_sdk._extensions.label_studio_tools.core.utils.io`):**
  - Inspected `get_local_path()` and `download_and_cache()`. Upstream `get_local_path()` writes persistent files into `user_cache_dir("label-studio")`, does not pass `timeout=` to `http_get()`, does not bound response size, does not restrict redirects/private IPs/metadata endpoints, and logs full URLs at `INFO`.
  - Consequently, `backend/image_loader.py` implements `SecureImageLoader` for ephemeral in-memory image retrieval while reusing SDK helpers (`concat_urls`, `encode_presign_fileuri`, `is_cloud_storage_uri`, `is_jwt_well_formed`) and attaching `SensitiveDataFilter` to `urllib3`/`urllib3.connectionpool`/`label_studio_ml.api` loggers.

---

## 6. Docker Build & Startup Commands

### CPU Build & Compose Startup (Default)
```bash
docker build --no-cache -t label-studio-yolov7-backend:cpu .
docker compose up -d yolov7-backend
```

### GPU Build & Startup (CUDA 11.8)
```bash
docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118 -t label-studio-yolov7-backend:cu118 .
docker compose --profile gpu up -d yolov7-backend-gpu
```

---

## 7. Actual Docker Build & Startup Evidence

- `docker build --no-cache -t label-studio-yolov7-backend:cpu .` → exited `0` (`2.46GB` disk usage, `543MB` content size), applied `yolov7_torch26_weights_only.patch`, verified `a207844b1ce82d204ab36d87d496728d3d2348e7`.
- `docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118 -t label-studio-yolov7-backend:cu118 .` → exited `0` (`10GB` disk usage, `3.28GB` content size).
- Non-root user and preserved notices inside container:
  ```text
  Container user: uid=10001(appuser) gid=10001(appuser) groups=10001(appuser)
  -rwxr-xr-x 1 appuser appuser  1613 Dec 11 17:48 /app/THIRD_PARTY_NOTICES.md
  -rw-r--r-- 1 root    root    35149 Dec 11 18:02 /opt/yolov7/LICENSE.md
  ```
- `docker compose up -d yolov7-backend` startup & health check:
  ```text
  NAME                          IMAGE                             COMMAND                  SERVICE          CREATED          STATUS                    PORTS
  label-studio-yolov7-backend   label-studio-yolov7-backend:cpu   "sh -c 'exec gunicor…"   yolov7-backend   17 seconds ago   Up 17 seconds (healthy)   0.0.0.0:9090->9090/tcp, [::]:9090->9090/tcp
  Compose /health: {"device":"cpu","fp16":false,"mapped_classes":5,"model_class":"YOLOv7MLBackend","model_version":"yolov7-public-v1","num_model_classes":80,"ready":true,"status":"UP"}
  ```
- Missing checkpoint startup failure (`weights: /models/nonexistent.pt`):
  - Exited with non-zero code `3` and logged `ConfigError` before serving requests.

---

## 8. Container CPU Inference Results

Executed inside read-only hardened CPU container (`--read-only --tmpfs /tmp:size=256M,mode=1777 --cap-drop ALL --security-opt no-new-privileges:true`, `/models:ro`, `/app/config/model.yaml:ro`):
```text
Health v1: {'device': 'cpu', 'fp16': False, 'mapped_classes': 4, 'model_class': 'YOLOv7MLBackend', 'model_version': 'yolov7-public-v1', 'num_model_classes': 80, 'ready': True, 'status': 'UP'}
Predict v1 bus dets: 5 labels: ['Person', 'Vehicle'] blank dets: 0 version: yolov7-public-v1
```

---

## 9. Container GPU Inference Results

Verified `--gpus all` passthrough on Docker Desktop WSL2 (`NVIDIA GeForce RTX 3050 Laptop GPU`, `4096 MiB`, Driver `537.70`) and real GPU container inference (`label-studio-yolov7-backend:cu118`):
```text
GPU fp16=False: health={'device': 'cuda:0', 'fp16': False, 'mapped_classes': 4, 'model_class': 'YOLOv7MLBackend', 'model_version': 'yolov7-gpu-fp16-false', 'num_model_classes': 80, 'ready': True, 'status': 'UP'} | dets=5
GPU fp16=True: health={'device': 'cuda:0', 'fp16': True, 'mapped_classes': 4, 'model_class': 'YOLOv7MLBackend', 'model_version': 'yolov7-gpu-fp16-true', 'num_model_classes': 80, 'ready': True, 'status': 'UP'} | dets=5
```

---

## 10. Configuration Validation Results

Verified via `tests/test_config.py`, `tests/test_label_mapping.py`, and `tests/test_service_m2.py`:
- Valid YAML + `IMAGE_ALLOWED_ORIGINS` env merge loads cleanly.
- Rejects empty `version`, invalid `image_size` (`0`, `641`, boolean `true`), out-of-range thresholds (`1.5`, `-0.1`, `iou: 1.2`), invalid `max_detections` (`0`, `500`), invalid `use_fp16` (`'yes'`, or `true` with `device: cpu`), remote `weights` URLs, missing checkpoint files, checkpoints outside `ALLOWED_MODEL_DIRS`, hardcoded secrets in YAML, empty `label_mapping`, unknown source model classes, and target labels absent from Label Studio XML.

---

## 11. Checkpoint Replacement & Rollback Evidence

Demonstrated end-to-end inside Docker without Python source modifications or image rebuild:
```text
Health v1: {'device': 'cpu', 'fp16': False, 'mapped_classes': 4, 'model_class': 'YOLOv7MLBackend', 'model_version': 'yolov7-public-v1', 'num_model_classes': 80, 'ready': True, 'status': 'UP'}
Predict v1 bus dets: 5 labels: ['Person', 'Vehicle'] blank dets: 0 version: yolov7-public-v1

Health v2: {'device': 'cpu', 'fp16': False, 'mapped_classes': 4, 'model_class': 'YOLOv7MLBackend', 'model_version': 'yolov7-tiny-v2', 'num_model_classes': 80, 'ready': True, 'status': 'UP'}
Predict v2 bus dets: 5 labels: ['Person', 'Vehicle'] version: yolov7-tiny-v2

Health rollback: {'device': 'cpu', 'fp16': False, 'mapped_classes': 4, 'model_class': 'YOLOv7MLBackend', 'model_version': 'yolov7-public-v1', 'num_model_classes': 80, 'ready': True, 'status': 'UP'}
```

---

## 12. Automated Test Summary

Command: `.\.venv\Scripts\python.exe -m pytest -v tests/`
Result: **`55 passed, 0 failed, 0 skipped`** (`82.75s`).

| Test Coverage Item (Part C) | Test Reference | Result |
| --- | --- | :---: |
| Milestone 1 regression suite | `tests/test_inference_m1.py` (`15` tests) | **PASS** |
| Upstream coordinate & confidence parity | `test_matches_upstream_detect_py_parity[bus.jpg]`, `[horses.jpg]` | **PASS** |
| Valid configuration loading | `test_load_valid_config` | **PASS** |
| Invalid configuration rejection | `test_rejects_invalid_model_parameters` (12 cases), `test_rejects_missing_checkpoint_and_outside_allowed_dir`, `test_rejects_secrets_in_yaml_and_empty_mapping` | **PASS** |
| Confidence & IoU threshold configuration | `test_confidence_and_iou_threshold_config_effects` | **PASS** |
| Class mapping & many-to-one & unmapped | `test_many_to_one_and_unmapped_classes` | **PASS** |
| Non-COCO class mapping fixture | `test_non_coco_custom_model_mapping`, `test_synthetic_non_coco_single_class_checkpoint_end_to_end` | **PASS** |
| Invalid target configuration | `test_case_sensitive_source_and_target_validation`, `test_invalid_target_label_xml_and_basic_auth` | **PASS** |
| Public & LS image retrieval / credential isolation | `test_public_image_retrieval_and_credential_isolation` | **PASS** |
| Invalid retrieval, timeout, oversize, invalid decode | `test_timeout_oversize_and_corrupt_image_errors`, `test_invalid_image_raises_error` | **PASS** |
| URL-origin restrictions & SSRF DNS rebinding | `test_blocks_untrusted_origins_metadata_local_files_and_bad_redirects`, `test_blocks_dns_rebinding_to_private_ip` | **PASS** |
| Log redaction (presigned query & auth headers) | `test_logs_never_contain_presigned_signature_or_auth_header` | **PASS** |
| Atomic checkpoint checksum & rollback on failure | `tests/test_download_weights.py` (3 tests) | **PASS** |
| Clean Docker CPU & GPU builds | `docker build` (`cpu` and `cu118`) | **PASS** |
| Docker CPU & GPU inference | `verify_docker_m2.py`, `verify_docker_gpu_m2.py` | **PASS** |
| Missing checkpoint startup failure | `test_uninitialized_health_returns_503_and_missing_checkpoint_fails_startup`, Docker exit `3` | **PASS** |
| Health and readiness | `test_uninitialized_health_returns_503_and_missing_checkpoint_fails_startup`, Docker & Compose `/health` | **PASS** |
| Standard YOLOv7, `yolov7-tiny` replacement, rollback | `test_service_predict_replacement_rollback_and_error_separation`, Docker replacement test | **PASS** |
| Valid empty detection separation | `test_blank_image_returns_zero_detections`, `test_service_predict_replacement_rollback_and_error_separation`, Docker CPU | **PASS** |

Regression smoke benchmark (`scripts/verify_milestone1.py` on `torch==2.7.1+cu118`):
- `yolov7.pt`: CPU (`314.3–407.4 ms`), CUDA FP32 (`54.7–68.1 ms`), CUDA FP16 (`71.3–80.4 ms`).
- `yolov7-tiny.pt`: CPU (`61.9–91.3 ms`), CUDA FP32 (`37.3–44.1 ms`), CUDA FP16 (`47.2–52.1 ms`).

---

## 13. Security & Confidentiality Checks

- No production Label Studio instance, S3 bucket, GCP project, or client confidential data/weights were accessed.
- No credentials or private checkpoints are committed to Git or baked into Docker images.
- `SecureImageLoader` enforces trusted origins, blocks `file://`, local paths, path traversal, metadata endpoints (`169.254.169.254`), private/loopback DNS rebinding, validates redirects hop-by-hop, strips Label Studio `Authorization` headers across origins, enforces timeouts/byte/pixel limits, keeps decoded images in memory only, and redacts presigned query strings and `Authorization` headers from logs (`urllib3.connectionpool`, `label_studio_ml.api`, root handler).
- `docker-compose.yml` configures non-root `uid=10001`, read-only root filesystem with `/tmp` tmpfs, `:ro` mounts for `/models` and `/app/config/model.yaml`, `cap_drop: [ALL]`, and `no-new-privileges:true`.

---

## 14. Outstanding Blockers

- **Target AWS hosting environment confirmation (pending from client):** Specific AWS service (EC2 vs ECS) and CPU/GPU allocation remain unconfirmed (needed for Milestone 4 deployment guide finalization, not a blocker for Milestone 2/3).
- **Real Label Studio 1.23.0 end-to-end browser workflow & private client checkpoint validation:** Local Label Studio 1.23.0 integration belongs to Milestone 3; private checkpoint validation belongs to client handoff.
- **Residual CVE constraints documented in Section 4:** `semver==3.0.4` (`CVE-2026-140095`) locked by upstream `label-studio-ml` (`semver~=3.0.2`), and `torch==2.7.1+cu118` (`CVE-2026-24747` on `weights_only=True` in `<2.10.0`) required by host Driver `537.70`.

---

## 15. Milestone 2 Acceptance Criteria Status

| Criterion | Status |
| --- | :---: |
| Working Milestone 1 inference engine preserved and functional | **PASS** |
| Security dependency concerns addressed / documented (`CVE-2025-32434` resolved; residual advisories audited & documented) | **PASS** |
| Service runs inside cleanly built Docker container | **PASS** |
| Model weights configurable externally | **PASS** |
| Class mappings configurable externally | **PASS** |
| Inference thresholds configurable externally | **PASS** |
| Model replacement and rollback demonstrated without source changes | **PASS** |
| Image retrieval restricted to trusted origins with SSRF/size/timeout controls | **PASS** |
| Errors clearly distinguishable from empty detections | **PASS** |
| Service health and readiness verified | **PASS** |
| Tests executed and documented | **PASS** |
| No production infrastructure or confidential client data accessed | **PASS** |

---

## 16. Tested Implementation Git Commit

- **Implementation Commit:** `c8ea57d06796e9a31a0798574d81ec0b9bfef403`
