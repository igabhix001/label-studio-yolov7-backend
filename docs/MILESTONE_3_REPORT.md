# MILESTONE 3 REPORT — Targeted M2 Review Fixes & Real Label Studio 1.23.0 Integration

## 1. Implementation & Baseline Metadata

- **Repository:** `https://github.com/igabhix001/label-studio-yolov7-backend`
- **Branch:** `main`
- **Prior Reviewed Milestone 2 Commit:** `c8ea57d06796e9a31a0798574d81ec0b9bfef403` (report commit `9b16931ab11029d7fb7990ba5f0ed6d7854bba51`)
- **Milestone 3 Implementation Commit SHA:** `60f6d15639a887e04bf8a89eaa8aeef00c2263e9`
- **Target Label Studio Version & Edition:** `1.23.0` (`Community`, container image `heartexlabs/label-studio:1.23.0`, confirmed via `GET /api/version`)
- **Upstream Model Source:** `WongKinYiu/yolov7` commit `a207844b1ce82d204ab36d87d496728d3d2348e7`
- **Upstream ML SDK Source:** `HumanSignal/label-studio-ml-backend` commit `465409e4dab333ca8976da109120b901ea64b3b5` (`label-studio-ml 2.0.1.dev0`, `label-studio-sdk 2.1.6`)

---

## 2. Status of Targeted Milestone 2 Senior Review Corrections (Part A)

| Review Item | Scope & Implementation | Verification Evidence | Status |
|---|---|---|---|
| **A1. Authenticated Docker health check** | Added in-process [backend/healthcheck.py](../backend/healthcheck.py), updated [Dockerfile](../Dockerfile) `HEALTHCHECK` to `CMD ["python", "-m", "backend.healthcheck"]`, reset `ml_api.BASIC_AUTH` and validated partial Basic Auth env vars in [_wsgi.py](../_wsgi.py). | Auth-enabled Docker container reported `healthy` while unauthenticated `GET /health` and `POST /predict` returned `HTTP 401`, and authenticated `GET /health` returned `HTTP 200` (`ready: True`). Container logs showed zero Basic Auth credentials. Covered in `tests/test_service_m2.py`. | **PASS** |
| **A2. Label Studio 1.23.0 auth verification** | Updated [backend/image_loader.py](../backend/image_loader.py) and [.env.example](../.env.example). Distinguishes non-JWT legacy keys (`Authorization: Token <key>`) from JWT Personal Access Tokens (`token_type == "refresh"`), exchanging PATs via `POST /api/token/refresh/` with thread-locked access-token caching (30s expiry skew, single 401 retry) and rejecting expired JWTs cleanly. Enforced `_is_authorized_ls_media_url` path whitelist (`/data/upload/`, `/data/local-files`, `/storage-data/uploaded`, `/tasks|projects/<id>/presign`). | Against live LS 1.23.0 (`api_tokens_enabled=True`, `legacy_api_tokens_enabled=False` default): PAT refresh exchange succeeded; legacy key rejected with `HTTP 401` by default and succeeded `(1080, 810, 3)` on relative & absolute media URLs when legacy tokens were temporarily enabled; arbitrary same-origin `/api/...` paths and cross-origin redirects received zero `Authorization` headers. | **PASS** |
| **A3. DNS rebinding & proxy bypass** | Added `_PinnedIPHTTPAdapter` and `sess.trust_env = False` in [backend/image_loader.py](../backend/image_loader.py). DNS resolution happens once per hop in `_resolve_and_validate_host` and TCP connects directly to the validated IP while preserving HTTP `Host` and HTTPS TLS SNI (`server_hostname` / `assert_hostname`). | `test_pinned_ip_prevents_dns_rebinding_toctou_and_ignores_env_proxies` verified `dns_lookups.count("label-studio") == 1` even with `HTTP_PROXY`/`HTTPS_PROXY` set, blocking DNS flip to private/loopback on a second lookup. Security scope documented below. | **PASS** |
| **A4. Dockerfile PyTorch build overrides** | Updated [Dockerfile](../Dockerfile) and [docker-compose.yml](../docker-compose.yml) to strip `^(torch|torchvision)==.*` from `requirements.txt`, pin installed `torch.__version__`/`torchvision.__version__` in `/tmp/torch-constraints.txt`, install remaining deps with `-c /tmp/torch-constraints.txt`, and run `pip check`. | Rebuilt `label-studio-yolov7-backend:cpu` (`torch 2.7.1+cpu`, `torchvision 0.22.1+cpu`), `label-studio-yolov7-backend:cu118` (`2.7.1+cu118`, `0.22.1+cu118`), and temporary override test `TORCH_VERSION=2.8.0` / `TORCHVISION_VERSION=0.23.0` (`2.8.0+cpu`, `0.23.0+cpu`), each passing `pip check` with zero broken requirements. | **PASS** |
| **A5. Residual dependency risk & secret redaction** | Added `_unwrap_exception_handler` + `_wrap_safe_endpoint` in [_wsgi.py](../_wsgi.py) so HTTP errors emit sanitized `{"status": code, "detail": ...}` with no `traceback` or query signatures (`?X-Amz-Signature=...`). Audited environment with `pip-audit` and traced transitive constraints. | `test_healthcheck_and_sanitized_errors` and live HTTP 500 checks confirmed zero tracebacks or signed query strings in HTTP responses/logs. Residual `pip-audit` findings (`semver 3.0.4`, skipped non-PyPI wheels) are recorded in Section 11 without suppression. | **PASS (documented)** |
| **A6. Regression suite** | Re-ran complete `pytest` suite after final code edits. | `.\.venv\Scripts\python.exe -m pytest -v tests/` → **58 passed, 0 failed, 0 skipped** in `70.99s`. | **PASS** |

---

## 3. Files Created and Modified

Committed in `60f6d15639a887e04bf8a89eaa8aeef00c2263e9`:

- **Modified:**
  - `.env.example` (documented JWT PAT vs legacy token and Basic Auth configuration)
  - `Dockerfile` (authenticated `HEALTHCHECK` + `/tmp/torch-constraints.txt` override lock)
  - `docker-compose.yml` (`TORCH_VERSION` and `TORCHVISION_VERSION` build-arg passthrough)
  - `_wsgi.py` (`ml_api.BASIC_AUTH` reset/validation and sanitized JSON error responses without tracebacks)
  - `backend/image_loader.py` (PAT refresh exchange + token cache, LS media path allowlist, `_PinnedIPHTTPAdapter` DNS-TOCTOU mitigation, `trust_env=False`, redacted logging)
  - `tests/test_image_loader.py` (added PAT refresh exchange, same-origin API header isolation, DNS-TOCTOU & proxy-ignore tests)
  - `tests/test_service_m2.py` (added Basic Auth healthcheck & sanitized error envelope tests)
- **Created:**
  - `backend/healthcheck.py` (Docker Basic-Auth-aware health/readiness check)
  - `docker-compose.ls-dev.yml` (isolated local Label Studio 1.23.0 + hardened CPU/GPU ML backend dev stack)
  - `scripts/smoke_test.py` (reproducible CLI `/health` + `/predict` validation script)
  - `docs/assets/m3/01..12*.png` (12 sanitized UI integration screenshots using public/synthetic data only)
- **Added in Report Commit:**
  - `docs/MILESTONE_3_REPORT.md`

---

## 4. Environment, Docker & Dependency Versions

- **Host OS & GPU:** Windows (host verification), NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM, NVIDIA Driver `537.70`)
- **Docker Tooling:** `Docker version 29.8.2, build 7fc2dff`, `Docker Compose version v5.6.0`
- **Label Studio Container:** `heartexlabs/label-studio:1.23.0` (`release: "1.23.0"`, `edition: "Community"`)
- **Host Python Environment (`.venv`):**
  - `Python 3.11.7`
  - `torch 2.7.1+cu118`, `torchvision 0.22.1+cu118`
  - `numpy 2.2.6`, `opencv-python-headless 4.12.0` (`cv2=4.12.0`), `PyYAML 6.0.4`, `Pillow 13.0.0`, `semver 3.0.4`
  - `label-studio-ml 2.0.1.dev0`, `label-studio-sdk 2.1.6`
- **Docker Images Verified:**
  - `label-studio-yolov7-backend:cpu` (`torch 2.7.1+cpu`, `torchvision 0.22.1+cpu`, `label-studio-sdk 2.1.6`, `semver 3.0.4`, `No broken requirements found.`)
  - `label-studio-yolov7-backend:cu118` (`torch 2.7.1+cu118`, `torchvision 0.22.1+cu118`, `label-studio-sdk 2.1.6`, `semver 3.0.4`)

---

## 5. Development Startup & Reproducible Smoke Test

### Isolated Label Studio 1.23.0 Startup

The file `docker-compose.ls-dev.yml` runs an isolated Label Studio 1.23.0 Community container (`ls-dev-1-23-0` on `8080`, separate `ls_dev_data` volume) alongside the hardened ML backend (`ls-dev-yolov7-backend` or `ls-dev-yolov7-backend-gpu` on `9090`, `read_only: true`, `cap_drop: ALL`, `no-new-privileges: true`, `./models:/models:ro`, external YAML `:ro`, `tmpfs /tmp`). Label Studio reaches the backend over the private Compose DNS name (`http://yolov7-backend:9090` or `http://yolov7-backend-gpu:9090`), and the backend reaches Label Studio via `LABEL_STUDIO_URL=http://label-studio:8080`.

```powershell
# CPU integration stack (set MODEL_CONFIG_FILE / auth vars in untracked local .env)
docker compose -f docker-compose.ls-dev.yml up -d

# GPU integration stack (stop CPU container first to avoid host port 9090 collision)
docker compose -f docker-compose.ls-dev.yml stop yolov7-backend
docker compose -f docker-compose.ls-dev.yml --profile gpu up -d yolov7-backend-gpu

# Clean teardown removing local test volume
docker compose -f docker-compose.ls-dev.yml --profile gpu down -v
```

### Reproducible Smoke Test Execution (`scripts/smoke_test.py`)

Executed against the live authenticated GPU container (`ls-dev-yolov7-backend-gpu`):

```text
.\.venv\Scripts\python.exe scripts/smoke_test.py --url http://127.0.0.1:9090 --min-detections 4
[HEALTH PASS] status=UP ready=True model_version=yolov7-gpu-v1 device=cuda:0 fp16=False mapped_classes=5
[PREDICT PASS] image='https://raw.githubusercontent.com/WongKinYiu/yolov7/main/inference/images/bus.jpg' model_version=yolov7-gpu-v1 regions=5 | Vehicle(0.96), Person(0.95), Person(0.93), Person(0.91), Person(0.77)
```

---

## 6. Label Studio Projects, Connection & Native Workflow Evidence

Three isolated public/synthetic test projects were created in Label Studio 1.23.0:

1. **Project 1 — `YOLOv7 Public Object Detection Baseline` (`id=1`):** Standard control names (`<Image name="image" value="$image"/>`, `<RectangleLabels name="label" toName="image">` with labels `obstacle`, `Object`, `Person`, `Vehicle`). Connected natively via UI **Settings → Model** to `http://yolov7-backend:9090` (Basic Auth enabled, **"Start model training on annotation submission"** left OFF). Covers 8 tasks: uploaded portrait `bus.jpg` (Task 1), landscape `zidane.jpg` (Task 2), square padded `bus_square.jpg` (Task 3), EXIF Orientation 6 `bus_exif6.jpg` (Task 4), blank dark `blank.jpg` (Task 5), unmapped `horses.jpg` (Task 6), public HTTPS `bus.jpg` (Task 7), and pre-annotated `bus_preannotated.jpg` with pre-existing human annotation `id=1` (Task 8).
2. **Project 2 — Alternate XML Schema (`id=2`):** Custom control/field names (`<Image name="frame_view" value="$photo_url"/>`, `<RectangleLabels name="det_boxes" toName="frame_view">`). Verified dynamic schema resolution (`from_name="det_boxes"`, `to_name="frame_view"`, `$photo_url`).
3. **Project 3 — `YOLOv7 Ground Obstacle Pre-Labeling` (`id=3`):** Single-class obstacle schema (`<Label value="obstacle"/>`) mapping 19 outdoor COCO classes to `obstacle` (`version: yolov7-obstacle-prelabel-v1`) on 7 public/synthetic outdoor lawn & park scenes (detailed in Section 7).

### Native Backend Connection & Core Shape/Orientation Verification

![ML Backend Connected in Label Studio UI](./assets/m3/01_ml_backend_connected.png)

*Figure 1: Native Label Studio 1.23.0 Model Settings showing `Connected` status for `http://yolov7-backend:9090` with `"Start model training on annotation submission"` disabled.*

![Portrait bus.jpg predictions](./assets/m3/02_predictions_portrait_bus.png)

*Figure 2: Project 1 Task 1 (`810x1080` portrait uploaded image via `/data/upload/1/...`) showing native YOLOv7 predictions (`Vehicle 0.96`, `Person 0.95/0.93/0.91/0.77`, `model_version=yolov7-public-v1`).*

![Landscape zidane.jpg predictions](./assets/m3/03_predictions_landscape_zidane.png)

*Figure 3: Project 1 Task 2 (`1280x720` landscape `zidane.jpg`) showing 3 aligned `Person` predictions (`0.96`, `0.92`, `0.25`).*

![Square padded bus predictions](./assets/m3/04_predictions_square_bus.png)

*Figure 4: Project 1 Task 3 (`1080x1080` square canvas) verifying accurate percentage coordinates across non-4:3 aspect ratios.*

![EXIF Orientation 6 predictions](./assets/m3/05_predictions_exif_bus.png)

*Figure 5: Project 1 Task 4 (`bus_exif6.jpg` stored transposed with EXIF Orientation tag `6`) displayed upright (`810x1080`) with boxes aligned properly via EXIF-aware loading.*

- **Blank & Unmapped Handling:** Task 5 (`blank.jpg`) and Task 6 (`horses.jpg` under Project 1 mapping) both returned `HTTP 200` with `result: []` (0 detections, no errors).
- **Pre-existing Annotation Preservation (Task 8):** Retrieving predictions for Task 8 (`bus_preannotated.jpg`) added a prediction entry without overwriting or modifying existing human annotation `id=1`.
- **Multi-Task Response Ordering:** `POST /predict` with `[Task 2 (zidane), Task 5 (blank), Task 1 (bus)]` returned counts `[3, 0, 5]` and `original_width` `[1280, 0, 810]` in exact task order.

### Actual `POST /predict` JSON Response Sample

Observed via `_wsgi.app.test_client().post('/predict', ...)` against `yolov7.pt` (`yolov7-public-v1`):

```json
{
  "results": [
    {
      "model_version": "yolov7-public-v1",
      "result": [
        {
          "from_name": "label",
          "id": "aa52e4a8b044",
          "image_rotation": 0,
          "original_height": 1080,
          "original_width": 810,
          "score": 0.959843,
          "to_name": "image",
          "type": "rectanglelabels",
          "value": {
            "height": 46.607817,
            "rectanglelabels": ["Vehicle"],
            "rotation": 0,
            "width": 97.825855,
            "x": 1.300491,
            "y": 21.36529
          }
        },
        {
          "from_name": "label",
          "id": "7e8fbc8d0d4d",
          "image_rotation": 0,
          "original_height": 1080,
          "original_width": 810,
          "score": 0.950329,
          "to_name": "image",
          "type": "rectanglelabels",
          "value": {
            "height": 45.175807,
            "rectanglelabels": ["Person"],
            "rotation": 0,
            "width": 17.62094,
            "x": 82.350373,
            "y": 36.35378
          }
        }
      ],
      "score": 0.903612
    }
  ]
}
```

### Mandatory Manual Review, Edit & Submission Workflow (Project 1 Task 1)

On Task 1 (`bus.jpg`), raw predictions were reviewed in the Label Studio UI: `2 Person` was resized/moved, `5 Person 0.77` deleted, `1 Vehicle` relabeled to `obstacle`, and manual `5 Object` added before clicking **Submit** and reopening the task.

![Human-edited and submitted annotation on Task 1](./assets/m3/06_human_edited_submitted_annotation.png)

*Figure 6: Reopened Task 1 (`#1`) showing the human-submitted annotation (`Update` button / `dev-annotator`) saved independently while original model prediction `yolov7-p...lic-v1` remains intact.*

---

## 7. Public Outdoor Obstacle Scene Testing & Client Pre-Annotation Workflow

To evaluate real-world pre-labeling behavior closely matching the client's outdoor lawn/park obstacle requirements (as defined in `Labeling & Training Documentation.pdf`: `obstacle` label for hazards on the lawn plus vertical obstacles capped below the horizon, while keeping flat empty turf negative with zero boxes), Project 3 (`YOLOv7 Ground Obstacle Pre-Labeling`, `<Label value="obstacle"/>`) was tested using a config-only YAML mapping (`model.version: yolov7-obstacle-prelabel-v1`) on 6 public outdoor lawn/park images from Wikimedia Commons plus 1 synthetic unobstructed green-turf negative image. **Zero domain heuristics or custom rules were added to Python source code.**

### Observed Raw Pre-Annotation Counts (COCO `yolov7.pt` → `obstacle`)

| Task | Public / Synthetic Image | Scene Content | Raw `obstacle` Detections | Observed Behavior vs. Client Labeling Guidelines |
|---|---|---|---|---|
| **11** | `bench_lawn.jpg` (`1280x1754`) | Park bench + partial left bench on lawn, right hedge, tall evergreens | **2** (`0.956`, `0.877`) | Correctly pre-labeled both park benches below the horizon. Adjacent non-COCO hedge/shrubs remain for human review or future custom model. |
| **12** | `person_lawn.jpg` (`1280x960`) | Lakeside park lawn with picnic tables, tree stump, wooden post, tree trunks | **6** (`0.801`, `0.717`, `0.675`, `0.615`, `0.585`, `0.320`) | Pre-labeled all picnic benches, but split the main foreground table into 3 overlapping boxes (`0.68`, `0.59`, `0.32`) and missed non-COCO lawn hazards (tree stump, post, tree bases). |
| **13** | `walking_on_grass.jpg` (`1280x960`) | Busy park lawn with people, bikes, bags, fence | **20** (0.25–0.79) | Detected people, bicycles, backpacks; crowded midground crowd creates dense pre-labels requiring human pruning to foreground/navigable hazards. |
| **14** | `open_lawn.jpg` (`1280x956`) | Grassy park grove with multiple tree trunks on lawn + tiny distant roadside car | **1** (`0.486` tiny `x=0.0, y=44.68, w=1.01%`) | Missed all tree trunks (`tree` is not a COCO class) and flagged a 1%-wide distant roadside car above/off the lawn corridor. Demonstrates concrete need for the client's custom `obstacle` weights during Milestone 4 handoff. |
| **15** | `soccer_ball_grass.jpg` (`1280x960`) | Close-up cropped soccer ball on grass | **0** | Public COCO weights did not fire on the tightly cropped ball; highlights why custom domain training + human review remains essential for small/close ground objects. |
| **16** | `clean_meadow.jpg` (`1280x960`) | Park grass with foreground boulders/bushes and distant cars near skyline | **5** (`0.252–0.561`, all `w=1.7–2.2%` near `y=49%`) | Ignored foreground rocks/bushes (non-COCO) while detecting distant cars along the horizon line. |
| **17** | `clean_turf_negative_synthetic.jpg` (`960x540`) | Clean unobstructed grass lawn & sky horizon (synthetic negative) | **0** | Returned clean empty prediction (`HTTP 200`, `result: []`) — zero false positives on negative grass frames. |

![Bench on lawn COCO-to-obstacle pre-annotations](./assets/m3/09_obstacle_bench_prelabel.png)

*Figure 7: Project 3 Task 11 (`bench_lawn.jpg`) displaying native COCO-mapped `obstacle` pre-annotations on both benches (`0.96`, `0.88`).*

### Manual Correction Workflow Following Client Below-Horizon Guidelines (Task 12)

On Project 3 Task 12 (`person_lawn.jpg`), the pre-annotations were manually reviewed and corrected inside the Label Studio UI strictly following `Labeling & Training Documentation.pdf` rules before clicking **Submit**:

1. **Removed duplicate/fragmented predictions:** Deleted two redundant partial bench detections (`0.68` and `0.59`) on the foreground picnic table.
2. **Adjusted existing prediction geometry:** Resized `4 obstacle 0.32` cleanly to `{x: 50.3, y: 55.4, width: 15.8, height: 6.8}` covering the full foreground picnic bench.
3. **Manually annotated missed non-COCO lawn hazards & enforced horizon capping:** Added 4 `obstacle` boxes (`tree stump` `{43.75, 57.08, 3.44, 3.79}`, `wooden post` `{39.06, 55.21, 1.72, 5.04}`, and both tall **left & center tree trunks capped strictly below the horizon/canopy line** `{7.97, 46.88, 5.47, 10.04}` and `{56.41, 46.88, 3.75, 8.37}`).
4. **Verified saved DB separation (`GET /api/tasks/12/`):** `Annotation id: 3` (`parent_prediction: 19`, `result count: 8` — 4 `origin: prediction` + 4 `origin: manual`) saved cleanly, while original 6-region `Prediction` (`model_version: yolov7-obstacle-prelabel-v1`) remained unchanged and **zero training events** fired in container logs.

| Before Correction (Raw Model Suggestion) | After Human Review (Saved Client-Guideline Annotation) |
|---|---|
| ![Raw lawn obstacle prelabels](./assets/m3/10_obstacle_lawn_prelabel.png) | ![Corrected lawn obstacle annotation](./assets/m3/11_obstacle_lawn_corrected.png) |

*Figures 8 & 9: Task 12 (`person_lawn.jpg`) before and after human correction per `Labeling & Training Documentation.pdf` — duplicate picnic-bench fragments consolidated, non-COCO stump/post added, and vertical tree trunks boxed strictly below the horizon line.*

---

## 8. Config-Only Model Replacement, Rollback & Parameter Tuning

All model swaps and threshold changes were performed strictly via mounted YAML edits (`MODEL_CONFIG_FILE`) and container restarts with zero Python edits or Docker image rebuilds:

1. **Replacement (`yolov7.pt` → `yolov7-tiny.pt`):** Switched to `yolov7-tiny-v2`. Retrieving predictions on Project 1 Task 2 (`zidane.jpg`) produced `2` boxes (`score=0.6844`) alongside the prior `yolov7-public-v1` (`3` boxes, `score=0.7101`) without altering Task 1 or Task 8 submitted annotations.
2. **Rollback (`yolov7-tiny-v2` → `yolov7-public-v1`):** Restored `m3_yolov7_public.yaml`, deleted Task 2's prior `yolov7-public-v1` prediction so Label Studio re-queued it, and verified fresh `yolov7-public-v1` retrieval (`3` boxes, `score=0.7101`).
3. **Observed Label Studio 1.23.0 Version-Caching Behavior:** Label Studio's `MLBackend.predict_tasks()` excludes tasks that already carry a stored `Prediction` matching the currently reported `model_version` (`Q(predictions_count__gt=0) & Q(predictions__model_version=model_version)`). Consequently:
   - Bumping `model.version` (e.g., `yolov7-public-v1` → `yolov7-tiny-v2` → `yolov7-gpu-v1`) triggers fresh predictions automatically on all selected tasks.
   - Rolling back to a previously used `model_version` string skips tasks that still hold old predictions from that exact version string unless those stale predictions are deleted first (or a distinct rollback version identifier such as `yolov7-public-v1-r2` is configured).
4. **Threshold Tuning & Invalid Target Label Rejection:**
   - Config-only `confidence_threshold: 0.85` (`yolov7-conf-085`): `bus.jpg` reduced `5 → 4`, `zidane.jpg` reduced `3 → 2`.
   - Config-only `iou_threshold: 0.05` (`yolov7-iou-005`): overlapping detections suppressed (`bus.jpg` → `3` boxes).
   - Invalid target label XML (`<Label value="UnknownOnly"/>`): `POST /predict` returned `HTTP 500` with `{"detail": "LabelMappingError: ...", "status": 500}` and zero `traceback`.

![Prediction versions comparison](./assets/m3/07_model_replacement_versions.png)

*Figure 10: Project 1 Predictions Settings displaying distinct prediction sets across `yolov7-public-v1` and `yolov7-tiny-v2`.*

![YOLOv7-tiny predictions displayed on Task 2](./assets/m3/08_yolov7_tiny_predictions_view.png)

*Figure 11: Task 2 showing active `yolov7-tiny-v2` predictions (`68.44%`, 2 objects) selectable alongside prior versions.*

---

## 9. CPU & GPU Container Integration Results (Part B10)

Both CPU and CUDA GPU containers were verified end-to-end **through the real Label Studio 1.23.0 Chrome UI** under hardened runtime flags (`read_only: true`, `cap_drop: ALL`, `no-new-privileges: true`, `:ro` model/config mounts):

- **CPU Container (`ls-dev-yolov7-backend`, `label-studio-yolov7-backend:cpu`):** Connected across Projects 1, 2, and 3; verified `id` → `uid=10001(appuser) gid=10001(appuser)`, zero `.jpg`/`.png` files under `/tmp`, and zero Basic Auth or PAT leaks in `docker logs`.
- **GPU Container (`ls-dev-yolov7-backend-gpu`, `label-studio-yolov7-backend:cu118`, `m3_yolov7_gpu.yaml`, `device: cuda:0`, `use_fp16: false`):**
  - Updated Project 1 Model URL in Label Studio UI to `http://yolov7-backend-gpu:9090` → `Connected`.
  - Container log confirmed `Loaded YOLOv7 checkpoint 'yolov7.pt' on cuda:0 (fp16=False, img_size=640, stride=32, classes=80)` and `uid=10001(appuser)`.
  - Triggered native UI `Retrieve Predictions` on Task 2 (`zidane.jpg`) → stored `Prediction id=25`, `model_version=yolov7-gpu-v1`, `3` detections, `score=0.7100`.
  - Container security check confirmed `/tmp` held only fontconfig/cache/torchscript helper files (0 `.jpg`/`.png` files persisted) and 0 secret leaks across container logs.

![GPU backend predictions inside Label Studio UI](./assets/m3/12_gpu_backend_predictions.png)

*Figure 12: Task 2 inside Label Studio 1.23.0 UI displaying native CUDA backend predictions (`yolov7-gpu-v1 · 71.00%`) alongside earlier CPU, threshold, and tiny model versions.*

---

## 10. Authentication, Mocked Cloud Storage & Error Handling Verification (Part B9)

- **Live Label Studio 1.23.0 Auth Modes:**
  - JWT PAT refresh exchange: verified across Projects 1, 2, 3 UI prediction retrievals.
  - Legacy Token when `legacy_api_tokens_enabled=False`: rejected cleanly (`ImageRetrievalError: HTTP 401...`).
  - Legacy Token when `legacy_api_tokens_enabled=True`: loaded `(1080, 810, 3)` on both relative `/data/upload/...` and absolute `http://127.0.0.1:8080/data/upload/...`.
  - Invalid API token: rejected cleanly with `ImageRetrievalError` (never coerced to empty annotation).
- **Live HTTP `/predict` Failure Semantics (`verify_m3_s3_errors.py`):**
  - Missing image reference (`data={}`): `HTTP 500` `{"detail": "ValueError: Task 901 is missing image reference under data['image'].", "status": 500}`
  - Untrusted image origin (`https://untrusted.example.invalid/img.jpg`): `HTTP 500` `{"detail": "ImageOriginError: ...", "status": 500}`
  - Nonexistent Label Studio media path: `HTTP 500` `{"detail": "ImageRetrievalError: HTTP 500 retrieving image...", "status": 500}`
  - Valid blank & unmapped-only tasks: `HTTP 200` with `result: []` (`yolov7-obstacle-prelabel-v1`).
  - *Per-request vs per-task error scope:* In `label-studio-ml` 2.0.1.dev0, `/predict` loops tasks sequentially inside `YOLOv7MLBackend.predict`; an exception on any task aborts the HTTP request with sanitized `HTTP 500` rather than returning a deceptive partial empty annotation.
- **MOCKED Cloud Storage (`s3://...` Presign / Error Handling via local HTTP mock server):**
  - *Explicit Mock Disclosure:* Real production AWS S3 access was not performed. Using a local `ThreadingHTTPServer` mocking `/tasks/55/presign/?fileuri=...` → `303` redirect to `/s3/...?X-Amz-Signature=...` (loopback check patched only inside the test):
    - `[B9 Mocked S3 Presign OK]`: predicted `1` task cleanly and confirmed `Authorization` header stripped (`None`) on S3 hop.
    - `[B9 Mocked Expired Presigned URL]`: raised `ImageRetrievalError` with `?X-Amz-Signature` stripped (`HTTP 403 retrieving image from 'http://127.0.0.1:<port>/s3/expired.jpg'`).
    - `[B9 Mocked Corrupt Image Bytes]`: raised `InvalidImageError` cleanly.
    - `[B9 Mocked Network Timeout]`: raised `ImageTimeoutError` cleanly (`1.0s`).

---

## 11. Automated Tests & Dependency Security Audit

### Pytest Suite After Final Edits

Command: `.\.venv\Scripts\python.exe -m pytest -v tests/`

- **Result:** **58 passed, 0 failed, 0 skipped** in `70.99s` (covered config validation, atomic weight checksum verification, PAT & Legacy auth, DNS TOCTOU + proxy-bypass blocking, coordinate conversion across landscape/portrait/square/EXIF-6, upstream `detect.py` IoU/coordinate/confidence parity on `bus.jpg` and `horses.jpg`, CPU/CUDA FP32/FP16 inference, non-COCO synthetic 1-class checkpoints, model replacement/rollback, Basic Auth `/health` & sanitized HTTP 500 responses).

### Dependency Security Audit (`pip-audit`)

Command: `.\.venv\Scripts\python.exe -m pip_audit`

- **Reported Vulnerability:**
  - `semver 3.0.4` → `CVE-2026-140095` (fix `3.1.3`).
  - **Root cause & impact:** `label-studio-ml 2.0.1.dev0` declares `semver~=3.0.2`, constraining `semver` below `3.1.0`. The YOLOv7 backend (`model.py` / `backend/*`) does not directly invoke `semver` string parsing on untrusted user inputs; Label Studio Server itself stays outside the backend process.
- **Skipped (Non-PyPI Wheels) & Residual Risk:**
  - `label-studio-ml (2.0.1.dev0)` (pinned Git commit; not skipped as "safe" — mitigated by Flask endpoint error sanitization, Basic Auth gating, and stateless API surface).
  - `torch (2.7.1+cu118)` & `torchvision (0.22.1+cu118)` (CUDA wheel local tag skipped by PyPI audit; `CVE-2025-32434` is patched in PyTorch >= `2.6.0`, legacy `weights_only=False` remains scoped strictly to operator-approved local checkpoints in `ALLOWED_MODEL_DIRS`, and no user-supplied checkpoint upload/URL loading exists).
  - *Action before Milestone 4 handoff:* Re-audit the confirmed AWS runtime wheel selection cleanly against PyPI / advisory feeds once the target AWS compute environment is finalized.

---

## 12. Remaining Production-Only Validation

1. Verify cross-cloud HTTPS connectivity from the client's Google Cloud Run Label Studio service to the final confirmed AWS ML backend endpoint (with ingress firewall rules and backend authentication).
2. Validate end-to-end presigned S3 image retrieval against the client's real private AWS S3 bucket using internal IAM credentials.
3. Validate the client's proprietary custom `obstacle`-trained YOLOv7 checkpoint (checkpoint compatibility, `class_names` inspection, below-horizon box accuracy review) inside the staging/production container.

---

## 13. Milestone 3 Acceptance Criteria Matrix

| Criterion | Evidence Summary | Status |
|---|---|---|
| Targeted M2 review findings addressed or escalated | A1–A6 resolved cleanly and verified via Docker + 58 pytest cases; residual `semver 3.0.4` upstream pin documented explicitly. | **PASS** |
| Label Studio 1.23.0 connects to real YOLOv7 backend | Connected natively via UI on Projects 1, 2, 3 (CPU) and Project 1 (GPU `cuda:0`) with `Ready=True`. | **PASS** |
| Predictions generated through native LS workflow | Native Data Manager `Retrieve Predictions` generated tasks on all 3 projects (15+ prediction runs including public & outdoor obstacle images). | **PASS** |
| Bounding boxes displayed accurately | Verified visually on portrait, landscape, square, EXIF-6, and outdoor lawn scenes (`02..05`, `09..12`). | **PASS** |
| Annotators review, edit, add, delete & submit | Verified on Project 1 Task 1 (`06_human_edited_submitted_annotation.png`) and Project 3 Task 12 client-guideline correction (`11_obstacle_lawn_corrected.png`). | **PASS** |
| Existing completed annotations remain unchanged | Task 8 preserved pre-existing `Annotation id=1`; Task 1 and Task 12 preserved original predictions untouched; 0 `/train` runs. | **PASS** |
| Configurable class mapping & inference params | Verified dynamic XML `from_name`/`to_name`/`$photo_url`, single-class `obstacle` mapping, invalid label error, `conf=0.85`, `iou=0.05`. | **PASS** |
| Config-only model replacement & rollback | Swapped `yolov7-public-v1` → `yolov7-tiny-v2` → rollback → `yolov7-gpu-v1` without code changes or image rebuilds. | **PASS** |
| Auth & image retrieval verified | Tested PAT refresh JWT, Legacy Token toggle (`401` off / `200` on), invalid creds, and mocked S3 presign/403/corrupt/timeout. | **PASS (S3 mocked)** |
| Actual Docker CPU & GPU + browser evidence | Verified both `ls-dev-yolov7-backend` (CPU) and `ls-dev-yolov7-backend-gpu` (`cuda:0`) inside Chrome UI (`read_only: true`, non-root `uid=10001`). | **PASS** |
| Regression suite passes & zero confidential data touched | `58 passed, 0 failed, 0 skipped`; only public images, synthetic fixtures, public weights, and ephemeral dev credentials used. | **PASS** |
