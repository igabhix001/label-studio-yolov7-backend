# Configuration Reference

The backend separates **non-sensitive inference settings** (YAML file mounted read-only at `/app/config/model.yaml` or `MODEL_CONFIG_PATH`) from **deployment environment variables and secrets**. Placing secret keys (`api_key`, `access_token`, `token`, `secret`, `password`, `basic_auth_pass`, `basic_auth_user`, `aws_access_key_id`, `aws_secret_access_key`) anywhere in the YAML file is rejected at startup (`ConfigError`).

---

## 1. YAML Configuration Schema (`configs/model.example.yaml`)

Validated at worker startup by `backend/config.py:load_config()`. Unknown top-level or nested keys fail startup immediately.

### `model` Section (Required)

| Field | Required | Default | Valid Values / Constraints | Purpose |
|---|---|---|---|---|
| `model.weights` | **Yes** | — | Non-empty local filesystem path inside `ALLOWED_MODEL_DIRS` (remote URLs prohibited) | Path to operator-approved WongKinYiu YOLOv7 `.pt` checkpoint |
| `model.version` | **Yes** | — | Non-empty string | Version identifier stamped onto every Label Studio prediction; update whenever weights or parameters change |
| `model.device` | No | `auto` | `auto`, `cpu`, `cuda`, `cuda:N`, or non-negative GPU integer index | Compute target. `auto` selects `cuda:0` if CUDA is available, else `cpu`. Requesting `cuda*` without CUDA raises `DeviceError` |
| `model.image_size` | No | `640` | Strict positive integer `>= 32`, multiple of `32` | Square letterbox target dimension passed to YOLOv7 preprocessing |
| `model.confidence_threshold` | No | `0.25` | Finite number in `[0.0, 1.0]` | Minimum objectness/class confidence kept after inference |
| `model.iou_threshold` | No | `0.45` | Finite number in `[0.0, 1.0]` | NMS Intersection-over-Union suppression threshold |
| `model.max_detections` | No | `300` | Strict integer in `[1, 300]` | Maximum post-NMS detections returned per image (`MAX_YOLOV7_DETECTIONS = 300`) |
| `model.use_fp16` | No | `false` | Boolean (`true` / `false`); rejected on CPU | Enables FP16 half-precision inference on supported CUDA GPUs (raises `ConfigError`/`DeviceError` if resolved device is CPU) |

### `label_mapping` Section (Required)

| Field | Required | Default | Valid Values / Constraints | Purpose |
|---|---|---|---|---|
| `label_mapping` | **Yes** | — | Non-empty dictionary mapping `checkpoint_class_name: LabelStudioLabel` | Case-sensitive map from class names read from the loaded `.pt` checkpoint to Label Studio `<Label value="..."/>` names |

Rules enforced by `backend/label_mapping.py`:
- Keys and values must be non-empty strings without leading/trailing whitespace.
- Every mapped source key must exist in the loaded checkpoint's `model.names`.
- Every mapped target label value must exist in the Label Studio project's `<RectangleLabels>` XML config during `/predict`.
- Multiple checkpoint classes may map to one target label (many-to-one, e.g., `car: Vehicle`, `bus: Vehicle`).
- Unmapped checkpoint classes detected during inference are silently dropped from predictions with non-sensitive debug logging.

### `image_retrieval` Section (Optional — defaults to `{}`)

| Field | Required | Default | Valid Values / Constraints | Purpose |
|---|---|---|---|---|
| `image_retrieval.timeout_seconds` | No | `30.0` | Finite number in `(0, 300]` | Per-hop connect (capped at `10s`) and read timeout for HTTP/HTTPS image retrieval |
| `image_retrieval.max_image_bytes` | No | `20971520` (`20 MiB`) | Strict positive integer | Maximum downloaded payload bytes before rejecting with `ImageSizeLimitError` |
| `image_retrieval.max_image_pixels` | No | `50000000` (`50 MP`) | Strict positive integer | Maximum decoded width × height pixel count to prevent decompression bombs |
| `image_retrieval.allowed_origins` | No | `[]` | List of origin URLs (`https://host[:port]` or `http://host[:port]`, no paths/queries/userinfo; wildcard subdomain `https://*.domain` supported) | Trusted external image origins merged with `IMAGE_ALLOWED_ORIGINS` and `LABEL_STUDIO_URL` |

### Complete Example (`configs/model.example.yaml` vs Custom Obstacle Model)

**Development / COCO public baseline:**

```yaml
model:
  weights: /models/yolov7.pt
  version: yolov7-public-v1
  device: auto
  image_size: 640
  confidence_threshold: 0.25
  iou_threshold: 0.45
  max_detections: 300
  use_fp16: false

label_mapping:
  person: Person
  car: Vehicle
  bus: Vehicle
  truck: Vehicle
  motorcycle: Vehicle

image_retrieval:
  timeout_seconds: 30
  max_image_bytes: 20971520
  max_image_pixels: 50000000
  allowed_origins:
    - https://raw.githubusercontent.com
```

**Production custom single-class obstacle example:**

```yaml
model:
  weights: /models/best.pt
  version: obstacle-v1
  device: auto
  image_size: 640
  confidence_threshold: 0.25
  iou_threshold: 0.45
  max_detections: 300
  use_fp16: false

label_mapping:
  obstacle: obstacle

image_retrieval:
  timeout_seconds: 30
  max_image_bytes: 20971520
  max_image_pixels: 50000000
```

*(Supply your bucket-specific S3 origins via `IMAGE_ALLOWED_ORIGINS` in environment config or list them explicitly under `image_retrieval.allowed_origins`.)*

---

## 2. Environment Variables (`.env.example`)

| Variable | Required? | Default (Code / Compose) | Purpose & Notes |
|---|---|---|---|
| `MODEL_CONFIG_PATH` | Yes (at runtime) | `/app/config/model.yaml` (Docker) | Filesystem path to active YAML config |
| `MODEL_CONFIG_FILE` | Compose only | `./configs/model.yaml` | Host path bind-mounted read-only to `/app/config/model.yaml` in `docker-compose*.yml` (created from `configs/model.example.yaml`) |
| `ALLOWED_MODEL_DIRS` | Recommended (`Docker: /models`) | `""` (empty = unrestricted in unit tests; `/models` in Docker) | `os.pathsep`-delimited allowed directories containing `model.weights` |
| `YOLOV7_DIR` | No | `/opt/yolov7` (Docker) / `third_party/yolov7` (host) | Directory of pinned `WongKinYiu/yolov7` checkout |
| `MODEL_DIR` | No | `/tmp/ls-ml-cache` (Docker) / `.` (SDK default) | Directory for upstream `label-studio-ml` internal `cache.db` (metadata only; images are decoded in RAM) |
| `ML_SERVER_BASIC_AUTH_USER` | **Mandatory in `docker-compose.yml`** | — (`BASIC_AUTH_USER` alias also supported) | HTTP Basic Auth username protecting `/health`, `/setup`, and `/predict`. Must be paired with password (`ConfigError` if only one is set) |
| `ML_SERVER_BASIC_AUTH_PASS` | **Mandatory in `docker-compose.yml`** | — (`BASIC_AUTH_PASS` alias also supported) | HTTP Basic Auth password (inject via secret manager / host `.env`, never commit) |
| `REQUIRE_BASIC_AUTH` | No | `true` (`docker-compose.yml`) / `false` (code default & `ls-dev`) | When `true`, refuses container startup with `ConfigError` unless both Basic Auth username and password are provided |
| `LABEL_STUDIO_URL` | Required for LS uploads / `s3://` presign | `""` | Base URL of Label Studio server reachable **from the backend container** (e.g., `https://label-studio.example.com` or `http://label-studio:8080`). Automatically trusted as an image origin |
| `LABEL_STUDIO_API_KEY` | Required for LS uploads / `s3://` presign | `""` (`LABEL_STUDIO_ACCESS_TOKEN` alias supported) | Supports **either** a Label Studio `1.23.0` Personal Access Token (JWT refresh token, exchanged automatically via `POST /api/token/refresh/` with cached short-lived Bearer token) **or** a Legacy API Token (if Legacy Tokens are enabled in Label Studio Organization Settings) |
| `IMAGE_ALLOWED_ORIGINS` | Recommended | `""` | Comma-separated origins appended to `image_retrieval.allowed_origins`. Prefer exact bucket origins in production (`https://<bucket>.s3.<region>.amazonaws.com`) over broad `https://*.s3...` wildcards |
| `BIND_ADDRESS` | Compose only | `127.0.0.1` (`docker-compose.yml`) | Host interface binding for published backend port; keep `127.0.0.1` behind a host TLS reverse proxy |
| `PORT` | No | `9090` | HTTP listening port inside container (and default published host port) |
| `WORKERS` | No | `1` | Gunicorn worker processes. Keep `1` on single-GPU or limited-VRAM hosts to prevent loading multiple copies of the model |
| `THREADS` | No | `1` | Gunicorn threads per worker. Inference runs under a process inference lock (`infer_lock`) for thread-safe sequential execution |
| `LOG_LEVEL` | No | `INFO` | Python root log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). Redaction filter strips query strings, userinfo, auth headers, and token fields across loggers |

*(Note: Batch-size YAML parameters are intentionally not exposed because `/predict` processes multi-task payloads sequentially per image in order.)*

---

## 3. Supported Image Reference Formats & Security Controls

1. **Label Studio Uploads & Storage Proxy Paths:** `/data/upload/...`, `/data/local-files?d=...`, `/storage-data/uploaded...` (relative paths or absolute URLs matching the exact `LABEL_STUDIO_URL` origin and whitelisted media endpoints).
2. **Label Studio Cloud Storage URIs (`s3://...`):** Resolved via `POST`/`GET` `{LABEL_STUDIO_URL}/tasks/{task_id}/presign/?fileuri=...`, following `302/303` redirects or JSON `{"presigned_url": "..."}` responses cleanly to allowed S3 origins while stripping Label Studio credentials before contacting S3.
3. **Approved Public/CDN HTTPS URLs:** Direct `https://` URLs matching `allowed_origins`.

All HTTP(S) hops enforce:
- DNS resolution pinning per hop (`_PinnedIPHTTPAdapter`) with normalized implicit ports (`80`/`443`), failing safely if a validated IP pin is absent.
- Disabled ambient HTTP/HTTPS environment proxies (`trust_env = False`).
- Blocked cloud metadata endpoints (`169.254.169.254`, `fd00:ec2::254`, `metadata.google.internal`, `metadata.goog`) and private/loopback IP ranges unless explicitly configured as an exact local origin host.
- TLS certificate and SAN hostname verification enabled (`server_hostname` & `assert_hostname`).
- Strict rejection of `file://`, `data:`, `ftp://`, raw filesystem paths, and URLs containing embedded user/password credentials.
