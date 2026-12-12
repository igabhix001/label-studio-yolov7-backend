# Troubleshooting Guide

Use this reference to diagnose build, startup, GPU, authentication, image retrieval, and Label Studio prediction issues. **Never disable Basic Authentication, origin allowlisting, or HTTPS TLS certificate verification as a production workaround.**

---

## 1. Docker Build Failures

- **PyTorch / `pip check` version mismatch after setting `TORCH_VERSION`:**
  - Verify `TORCH_VERSION` and `TORCHVISION_VERSION` are compatible pairs from the same PyTorch wheel index (`TORCH_INDEX_URL`) and pass `--no-cache` if stale layers cached old arguments:
    ```bash
    docker compose build --no-cache yolov7-backend
    ```
- **Upstream GitHub clone timeout (`setup_yolov7.py` / `setup_label_studio_ml.py`):**
  - Confirm outbound HTTPS (`443`) to `github.com` and `pypi.org` / `download.pytorch.org` from the Docker build host.

---

## 2. Container Startup & Model Initialization Failures

- **Container exits immediately or `STATUS` stays `unhealthy`:**
  - Inspect logs cleanly (sensitive tokens/queries are automatically filtered):
    ```bash
    # CPU container:
    docker logs --tail 100 label-studio-yolov7-backend
    # OR GPU container:
    docker logs --tail 100 label-studio-yolov7-backend-gpu
    ```
- **Missing checkpoint (`ConfigError: Configured model.weights does not exist`, `outside ALLOWED_MODEL_DIRS`, or `PermissionError`):**
  - Ensure the `.pt` file exists in host `./models/` and `model.weights` in `configs/model.yaml` points to `/models/<filename>.pt` (inside `ALLOWED_MODEL_DIRS=/models`), and `.env` points `MODEL_CONFIG_FILE=./configs/model.yaml`.
  - Ensure container `UID/GID 10001` (`appuser`) can traverse `./models` and read the checkpoint without running the container as `root`:
    - Public weights (`scripts/download_public_weights.py`): sets `0644` cleanly (`chmod 0755 models` if directory was stricter).
    - Private checkpoints: avoid world-readable permissions (`644`/`777`); assign `sudo chgrp 10001 models models/best.pt && sudo chmod 0750 models && sudo chmod 0640 models/best.pt`.
- **Incompatible checkpoint (`CheckpointLoadError` / `AttributeError` / missing `stride` or `names`):**
  - Only **original WongKinYiu YOLOv7** `.pt` checkpoints are supported (`models/experimental.py:attempt_load`). Ultralytics YOLOv8/YOLO11 or Hugging Face weights will fail cleanly at startup.
- **Invalid configuration (`ConfigError`):**
  - Check YAML syntax and field constraints in [`docs/CONFIGURATION.md`](./CONFIGURATION.md): `image_size` must be a multiple of `32`, `confidence_threshold`/`iou_threshold` in `[0.0, 1.0]`, `max_detections` in `[1, 300]`, non-empty `label_mapping`, and zero secret keys inside YAML.
  - Ensure `ML_SERVER_BASIC_AUTH_USER` and `ML_SERVER_BASIC_AUTH_PASS` are either **both set** or **both empty** (partial Basic Auth raises `ConfigError`).

---

## 3. CPU / GPU & CUDA Issues

- **Port `9090` conflict starting GPU service (`Bind for ...:9090 failed: port is already allocated`):**
  - Stop the CPU container before starting GPU (`docker compose stop yolov7-backend`), or configure distinct `PORT` values.
- **CUDA unavailable (`DeviceError: CUDA device 'cuda:0' requested, but CUDA is unavailable on this host`):**
  - Verify host NVIDIA driver (`nvidia-smi`), ensure the image built with `--profile gpu` (`cu118` or matching CUDA wheel index), and confirm NVIDIA Container Toolkit works (`docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi`).
  - Setting `model.device: auto` allows safe fallback to `cpu` when no GPU is present (must keep `use_fp16: false`).
- **GPU `cudaErrorDevicesUnavailable` / driver incompatibility:**
  - Newer PyTorch CUDA builds (`2.8+`) require newer host NVIDIA drivers. On older drivers (e.g., `537.70`), use the verified `cu118` / PyTorch `2.7.1` image or run CPU inference (`device: cpu`, `use_fp16: false`).
- **FP16 on CPU rejected (`model.use_fp16=true is incompatible with model.device='cpu'`):**
  - Set `use_fp16: false` unless running on a validated CUDA GPU (`use_fp16: true` rejected on CPU by design).
- **CUDA Out of Memory (`InferenceError: CUDA out of memory during YOLOv7 inference`):**
  - Keep `WORKERS=1` and `THREADS=1` so only one model instance sits in VRAM.
  - Lower `model.image_size` (e.g., from `1280` to `640`), disable `use_fp16` only if testing compatibility or keep memory usage minimal, ensure no unrelated GPU workloads share the device, or switch `device: cpu`.

---

## 4. Health Check, Authentication & Connection Errors

- **Docker healthcheck failing (`unhealthy`):**
  - Run the authenticated healthcheck inside the running container (reads Basic Auth from container env without exposing passwords on CLI):
    ```bash
    # CPU container:
    docker exec label-studio-yolov7-backend python -m backend.healthcheck ; echo "exit=$?"
    # OR GPU container:
    docker exec label-studio-yolov7-backend-gpu python -m backend.healthcheck ; echo "exit=$?"
    ```
  - Wait out `start_period=30s` if model loading takes ~15–25s on cold start.
- **HTTP `401 Unauthorized` from `/health` or `/predict`:**
  - Backend Basic Auth is enabled; verify Label Studio's Model Settings **Basic Auth user / pass** match `ML_SERVER_BASIC_AUTH_USER` and `ML_SERVER_BASIC_AUTH_PASS` in `.env` / Secrets Manager.
- **Label Studio cannot connect to backend (`ConnectionError` / timeout during Settings → Model → Save):**
  - Verify Label Studio server (e.g., Cloud Run) can reach the backend's HTTPS URL via DNS and VPC/firewall/security groups (see [`docs/AWS_DEPLOYMENT.md`](./AWS_DEPLOYMENT.md)).
  - Inside `docker-compose.ls-dev.yml`, use `http://yolov7-backend:9090` (not `http://localhost:9090`).
  - Verify `/health` (`HTTP 200`, `"ready": true`) from an authorized host without exposing credentials in shell arguments:
    ```bash
    python3 scripts/smoke_test.py --env-file .env --url https://<backend-domain> --health-only
    ```

---

## 5. Image Retrieval, Token & Presigned URL Errors

- **HTTP `401` / `ImageRetrievalError` fetching `/data/upload/...`:**
  - Verify `LABEL_STUDIO_URL` (reachable from the backend container!) and `LABEL_STUDIO_API_KEY` are set.
  - Check token type: Label Studio `1.23.0` enables **Personal Access Tokens (JWT refresh tokens)** by default and disables Legacy Tokens by default (`legacy_api_tokens_enabled=False`). Supplying a disabled Legacy Token yields `HTTP 401`; generate a Personal Access Token in Label Studio **Account & Settings → Personal Access Tokens**, or inspect Organization JWT settings.
  - If your JWT PAT expired, rotate `LABEL_STUDIO_API_KEY` and restart the container.
- **`ImageOriginError: Image URL origin is not in configured trusted origins`:**
  - Add the exact bucket/CDN origin (for example `https://<your-bucket>.s3.<region>.amazonaws.com`) to `IMAGE_ALLOWED_ORIGINS` or `image_retrieval.allowed_origins` in YAML. Prefer exact origins in production rather than broad wildcards.
- **`ImageRetrievalError` on presigned S3 URL (`HTTP 403`):**
  - Presigned URLs expire quickly if stale or mis-synced with system clock (`ntpd`/`chrony`). Trigger **Retrieve Predictions** again so Label Studio issues a fresh `/tasks/{id}/presign/` redirect, and verify S3 bucket IAM policy permits `s3:GetObject`.
  - Confirm no corporate HTTP proxy (`HTTP_PROXY`/`HTTPS_PROXY`) is expected (the backend disables ambient proxies by design via `trust_env=False`).
- **DNS rebinding / missing pin failure (`Refusing HTTP request without a validated destination IP pin`):**
  - Indicates transient DNS failure or disallowed private/link-local/metadata IP (`169.254.169.254`, private CIDR when not explicitly local-trusted). Ensure target domains resolve cleanly to public IPs (or explicit local hostnames in `allowed_origins`).

---

## 6. Class Mapping, XML & Prediction Display Issues

- **`LabelMappingError: Configured label_mapping references model class(es) not present in loaded checkpoint`:**
  - Inspect `names` directly with the backend container (see command in [`docs/MODEL_REPLACEMENT.md`](./MODEL_REPLACEMENT.md)) and match key spelling/casing strictly in `configs/model.yaml`.
- **`LabelMappingError: Configured target label(s) do not exist in Label Studio labeling config`:**
  - Check spelling and capitalization between `label_mapping` target values (e.g., `Vehicle` vs `vehicle`) and your `<Label value="..."/>` elements in Label Studio XML.
- **Valid image produces 0 predictions (`Predictions: 0` or empty result list `[]`):**
  - Normal when: (a) image contains no objects matching the model (`HTTP 200`, `result: []`), (b) detections all scored below `confidence_threshold`, or (c) all detections belong to classes intentionally omitted from `label_mapping`.
  - Temporarily inspect raw detections or lower `confidence_threshold` in `configs/model.yaml` + bump `model.version` + restart to verify.
- **Predictions not updating after changing checkpoint or threshold (`Previously cached predictions`):**
  - Label Studio `1.23.0` skips tasks that already hold stored predictions matching the backend's current `model_version`. Always assign a new `model.version` (or rollback version like `obstacle-v1-rollback-1`) before clicking **Retrieve Predictions**.
- **Misaligned bounding boxes (`EXIF rotation` or wrong scale):**
  - Confirm task images are standard JPEG/PNG/WebP/BMP decoded without upstream custom client transforms; the backend runs `ImageOps.exif_transpose` before inference and converts `(x1, y1, x2, y2)` back to `[0, 100]` percentages of `original_width` × `original_height`.
