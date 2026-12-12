# MILESTONE 4 REPORT — Final Release Corrections, AWS Deployment Package & Handoff

## 1. Release & Baseline Metadata

- **Repository:** `https://github.com/igabhix001/label-studio-yolov7-backend` (public visibility unchanged)
- **Branch:** `main`
- **Prior Reviewed Milestone 3 Implementation Commit:** `60f6d15639a887e04bf8a89eaa8aeef00c2263e9` (report `ffaead4`)
- **Final Implementation Commit SHA:** `fd2e51831bb1e882fb56cc60a864b6ffad00a251`
- **Contract Scope:** Inference-only WongKinYiu YOLOv7 backend (`a207844b1ce82d204ab36d87d496728d3d2348e7`) integrated with Label Studio `1.23.0` (`465409e4dab333ca8976da109120b901ea64b3b5`). Zero model training, custom dashboards, or billable AWS infrastructure provisioning implemented.

---

## 2. Targeted Milestone 4 Review Corrections (Part A)

| Review Item | Resolution | Verification | Status |
|---|---|---|---|
| **A1. Implicit-port DNS pinning** | Added `_normalize_port(port, scheme)` (`80` for HTTP, `443` for HTTPS) across `_origin_of`, `_validate_http_target`, `_refresh_access_token`, `fetch_image_bytes`, `_lookup_pinned_ip`, and `_PinnedIPHTTPAdapter.build_connection_pool_key_attributes` in [`backend/image_loader.py`](../backend/image_loader.py). Added `require_pin_fn` (`_is_pin_required`) fail-safe refusing unpinned HTTP connections with `ImageOriginError` while preserving HTTP `Host`, HTTPS TLS `server_hostname` (SNI), `assert_hostname` SAN verification, `verify=True`, redirect validation, metadata blocking, and `trust_env=False`. | Extended [`tests/test_image_loader.py`](../tests/test_image_loader.py) with `test_adapter_pins_implicit_and_explicit_ports_and_fails_without_pin` and `test_actual_adapter_connection_binds_pinned_ip_on_implicit_ports` (`urllib3.util.connection.create_connection` & `HTTPSConnectionPool.urlopen` socket/TLS binding checks). Also executed live implicit-port HTTPS `https://raw.githubusercontent.com/.../bus.jpg` inference via Flask test client, `scripts/smoke_test.py`, and Label Studio `1.23.0` (`5` regions, `HTTP 200`). | **PASS** |
| **A2. Dependency security assessment & release container audit** | Created [`patches/label_studio_ml_semver.patch`](../patches/label_studio_ml_semver.patch) + [`scripts/setup_label_studio_ml.py`](../scripts/setup_label_studio_ml.py) widening upstream `label-studio-ml` metadata `semver~=3.0.2` → `semver>=3.1.3,<4.0` without bypassing pip resolution (`--no-deps` never used), upgraded `semver==3.2.1` and `setuptools==84.2.1` in [`requirements.txt`](../requirements.txt), and preserved `torch==2.7.1` / `torchvision==0.22.1` local CPU/CUDA compatibility (`patches` glob fixed in [`scripts/setup_yolov7.py`](../scripts/setup_yolov7.py)). Audited actual release CPU and GPU containers + host `.venv`. | Inside `label-studio-yolov7-backend:cpu`, `label-studio-yolov7-backend:cu118`, and `.venv`, `pip-audit` reported **`No known vulnerabilities found`** (`pip check` = 0 broken dependencies). Previously detected `semver 3.0.4` (`CVE-2026-140095`) and container `setuptools 79.0.1` (`PYSEC-2026-3447`, `GHSA-xmj3-9gf7-h52w`) are eliminated. Skipped non-PyPI packages and independent OSV findings for `torch==2.7.1` are transparently recorded in Section 5 without suppression. | **PASS (PyTorch escalation documented)** |
| **A3. Final deployment configuration review** | Updated [`_wsgi.py`](../_wsgi.py) (`REQUIRE_BASIC_AUTH` runtime enforcement), [`docker-compose.yml`](../docker-compose.yml) (default loopback `BIND_ADDRESS=127.0.0.1`, `REQUIRE_BASIC_AUTH=true`, `:ro` mounts, non-root `uid=10001`, shared `x-backend-common` anchor, explicit single-service warning for shared port `9090`), [`docker-compose.ls-dev.yml`](../docker-compose.ls-dev.yml) (`DEVELOPMENT ONLY` warning, loopback port binding, single-backend note), and [`.env.example`](../.env.example). | Verified `docker compose build` runs secret-free; `REQUIRE_BASIC_AUTH=true` with empty credentials exits non-zero (`ConfigError`); `backend.healthcheck` succeeds with Basic Auth enabled; `docker compose --profile gpu config --quiet` validates cleanly. | **PASS** |
| **A4. Repository hygiene & licensing** | Audited all 58 tracked files and full Git commit history (`ec1e3a4`, `c8ea57d`, `9b16931`, `60f6d15`, `ffaead4`, `fd2e518`) — zero credentials, private weights, datasets, or confidential client files exist in VCS. Added verbatim license directory [`licenses/`](../licenses/) (`GPL-3.0-YOLOv7.md` & `APACHE-2.0-label-studio-ml-backend.txt`), preserved `/app/licenses/` and `patches/` in [`Dockerfile`](../Dockerfile), updated [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) with complete upstream GPL-3.0/Apache-2.0 notes, patch disclosures, Wikimedia Commons attributions, and explicit escalation of top-level repository licensing. | All Wikimedia Commons outdoor photographs shown in `docs/assets/m3/09..11.png` verified under open redistributable licenses (`Public domain`, `CC BY 4.0`, `CC BY-SA 3.0/4.0`) with full attribution recorded; zero restricted/NC assets committed. Top-level project `LICENSE` intentionally withheld pending client/legal selection under GPL-3.0 compatibility rules. | **PASS** |

---

## 3. Files Created and Modified in Milestone 4 (`fd2e51831bb1e882fb56cc60a864b6ffad00a251` + Report)

- **Modified:**
  - `.env.example`, `.gitignore`, `Dockerfile`, `docker-compose.yml`, `docker-compose.ls-dev.yml`
  - `_wsgi.py`, `backend/image_loader.py`
  - `requirements.txt`, `scripts/setup_yolov7.py`, `THIRD_PARTY_NOTICES.md`
  - `tests/test_image_loader.py`, `tests/test_service_m2.py`
- **Created:**
  - `README.md`
  - `docs/INSTALLATION.md`, `docs/CONFIGURATION.md`, `docs/AWS_DEPLOYMENT.md`, `docs/LABEL_STUDIO_INTEGRATION.md`, `docs/MODEL_REPLACEMENT.md`, `docs/TROUBLESHOOTING.md`, `docs/TEST_REPORT.md`
  - `licenses/GPL-3.0-YOLOv7.md`, `licenses/APACHE-2.0-label-studio-ml-backend.txt`
  - `patches/label_studio_ml_semver.patch`, `scripts/setup_label_studio_ml.py`
  - `docs/MILESTONE_4_REPORT.md` (this report)

---

## 4. Final Tracked Repository Structure

Verified via `git ls-files` (`59` tracked files including this report):

```text
label-studio-yolov7-backend/
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── README.md
├── THIRD_PARTY_NOTICES.md
├── _wsgi.py
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── healthcheck.py
│   ├── image_loader.py
│   ├── inference.py
│   ├── label_mapping.py
│   └── predictions.py
├── configs/
│   └── model.example.yaml
├── docker-compose.ls-dev.yml
├── docker-compose.yml
├── docs/
│   ├── AWS_DEPLOYMENT.md
│   ├── CONFIGURATION.md
│   ├── INSTALLATION.md
│   ├── LABEL_STUDIO_INTEGRATION.md
│   ├── MILESTONE_1_REPORT.md
│   ├── MILESTONE_2_REPORT.md
│   ├── MILESTONE_3_REPORT.md
│   ├── MILESTONE_4_REPORT.md
│   ├── MODEL_REPLACEMENT.md
│   ├── TEST_REPORT.md
│   ├── TROUBLESHOOTING.md
│   └── assets/m3/ (01_ml_backend_connected.png .. 12_gpu_backend_predictions.png)
├── licenses/
│   ├── APACHE-2.0-label-studio-ml-backend.txt
│   └── GPL-3.0-YOLOv7.md
├── model.py
├── models/.gitkeep
├── patches/
│   ├── label_studio_ml_semver.patch
│   └── yolov7_torch26_weights_only.patch
├── pyproject.toml
├── requirements-dev.txt
├── requirements.txt
├── scripts/
│   ├── download_public_weights.py
│   ├── setup_label_studio_ml.py
│   ├── setup_yolov7.py
│   ├── smoke_test.py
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

## 5. Dependency Security Audit & PyTorch Assessment

### Container & Host `pip-audit` Output
Run directly inside rebuilt `label-studio-yolov7-backend:cpu`, `label-studio-yolov7-backend:cu118`, and `.venv`:
- **Audited PyPI dependencies:** **`No known vulnerabilities found`** (`semver==3.2.1`, `setuptools==84.2.1`, `Flask==3.1.3`, `gunicorn==27.0.1`, `requests==2.34.2`, `label-studio-sdk==2.1.6`, `pillow==13.0.0`, `numpy==2.2.6`, `opencv-python-headless==4.12.0.88`, `PyYAML==6.0.4`).
- **Skipped by `pip-audit` (Non-PyPI sources — NOT treated as vulnerability-free):**
  - `label-studio-ml (2.0.1.dev0)` (local Git source `465409e4dab333ca8976da109120b901ea64b3b5`).
  - `torch (2.7.1+cpu` / `2.7.1+cu118)` and `torchvision (0.22.1+cpu` / `0.22.1+cu118)` (`+cpu`/`+cu118` wheel tags).

### OSV Advisory Review of PyTorch `2.7.1` & Production Recommendation
- **Why `2.7.1` is preserved as baseline:** `2.7.1` is the final release built on PyTorch's CUDA `11.8` index compatible with the development host's NVIDIA Driver `537.70`.
- **OSV Findings (`api.osv.dev`):** `torchvision==0.22.1` lists `0` OSV advisories. `torch==2.7.1` lists **11 OSV advisories** (including `CVE-2026-24747` via untrusted checkpoint files under `weights_only=True`, `CVE-2025-3730`, `CVE-2025-3001`, `CVE-2025-3000`, `CVE-2025-2999`, `CVE-2025-55551`, `CVE-2025-55552`, `CVE-2025-55554`, `CVE-2026-4538`), whereas PyTorch `>=2.13.0` (`2.13.0`, `2.14.0`, `2.15.0`) reports **0 OSV advisories**.
- **Mitigations & AWS Action:** Checkpoints are loaded strictly from operator-controlled paths inside `ALLOWED_MODEL_DIRS` (no uploads/remote URLs), no `torch.jit.script` / `lstm_cell` / `unpack_sequence` APIs run on untrusted data, and the service sits behind Basic Auth + TLS termination. Before production cutover on CPU-only AWS hosts or modern AWS GPU drivers (`>=560+`), evaluate overriding `TORCH_VERSION` / `TORCHVISION_VERSION` build-args to PyTorch `>=2.13` and validate against the target AWS host.

---

## 6. Clean Installation, Regression Tests & Documentation Verification

### D1. Isolated Clean Checkout Installation Test
Executed from a fresh temporary directory containing only deliverable files (no `.venv`, local weights, upstream clones, or `.env` copied from workspace):
1. `python scripts/download_public_weights.py --weights yolov7.pt yolov7-tiny.pt` → both SHA-256 verified (`75,587,165` and `12,639,769` bytes).
2. `docker compose build yolov7-backend` (CPU build, zero secrets) → succeeded cleanly.
3. `docker compose up -d yolov7-backend` → `/health` returned `401` unauthenticated, `200` authenticated (`ready: True`).
4. `scripts/smoke_test.py` (`bus.jpg` public HTTPS implicit port `443`) → `5` regions (`Vehicle(0.96), Person(0.95)...`, `yolov7-public-v1`).
5. Config-only swap (`yolov7-tiny.pt` / `yolov7-tiny-d1`) → `5` regions; rollback (`yolov7.pt` / `yolov7-public-v1-r2`) → `5` regions.
6. GPU smoke (`docker compose --profile gpu up -d yolov7-backend-gpu`) → `[HEALTH PASS] device=cuda:0` and `5` regions (`yolov7-gpu-d1`).
7. Native Label Studio `1.23.0` stack (`docker-compose.ls-dev.yml`) → connected via `/api/ml/` (`state=CO`), retrieved `5` detections on `bus.jpg` (`score=0.9036`), tore down cleanly (`down -v`).

### Measured Container Resources & Latency Summary
- **CPU Container (`label-studio-yolov7-backend:cpu`):** Image size `2.47 GB`, runtime RAM after inference `720.3 MiB`.
- **GPU Container (`label-studio-yolov7-backend:cu118`):** Image size `10.0 GB`, runtime container RAM `4.751 GiB`, GPU VRAM `1680 MiB / 4096 MiB` (`RTX 3050`, Driver `537.70`).

### D2. Final Automated Regression Results
Command: `.\.venv\Scripts\python.exe -m pytest -v tests/`
- **Result:** **`60 passed, 0 failed, 0 skipped`** in `67.46s` (including both new implicit/explicit DNS adapter connection tests and `REQUIRE_BASIC_AUTH=true` test).

### D3. Automated Documentation Verification
Verified mechanically across all `12` Markdown files (`README.md`, `THIRD_PARTY_NOTICES.md`, `docs/*.md`):
- All relative links and screenshot paths resolve cleanly (`0` broken links).
- `configs/model.example.yaml` and all `3` documented YAML snippets load cleanly via `backend.config.load_config`.
- All `5` CLI helper scripts execute `--help` with exit code `0` from repository root.
- Both `docker-compose.yml` and `docker-compose.ls-dev.yml` pass `docker compose ... --profile gpu config --quiet`.
- Client docs contain zero embedded test passwords or unsupported fields.

---

## 7. Contractual Deliverables Checklist (Part E)

| # | Deliverable | Repository Artifact(s) | Status |
|---|---|---|---|
| 1 | Complete source code | `model.py`, `_wsgi.py`, `backend/*` | **Delivered** |
| 2 | Dockerfile | `Dockerfile` | **Delivered** |
| 3 | Docker Compose configuration | `docker-compose.yml` | **Delivered** |
| 4 | Local integration test stack | `docker-compose.ls-dev.yml` | **Delivered** |
| 5 | Pinned dependency configuration | `requirements.txt`, `requirements-dev.txt`, `patches/`, `scripts/setup_*.py` | **Delivered** |
| 6 | Example environment file | `.env.example` | **Delivered** |
| 7 | Example model configuration | `configs/model.example.yaml` | **Delivered** |
| 8 | Public checkpoint download scripts | `scripts/download_public_weights.py` | **Delivered** |
| 9 | Automated tests | `tests/*.py` (`60` passing tests) + `scripts/smoke_test.py` | **Delivered** |
| 10 | Final testing report | `docs/TEST_REPORT.md` | **Delivered** |
| 11 | Installation documentation | `README.md`, `docs/INSTALLATION.md` | **Delivered** |
| 12 | Configuration documentation | `docs/CONFIGURATION.md` | **Delivered** |
| 13 | AWS deployment documentation | `docs/AWS_DEPLOYMENT.md` | **Delivered** |
| 14 | Label Studio integration documentation | `docs/LABEL_STUDIO_INTEGRATION.md` | **Delivered** |
| 15 | Model replacement & rollback documentation | `docs/MODEL_REPLACEMENT.md` | **Delivered** |
| 16 | Troubleshooting documentation | `docs/TROUBLESHOOTING.md` | **Delivered** |
| 17 | Applicable licenses & third-party notices | `THIRD_PARTY_NOTICES.md`, `licenses/*` | **Delivered (top-level license escalated)** |

---

## 8. Known Limitations, Pending Production Inputs & Client Validation

- **Pending AWS Infrastructure Inputs (Deployment Not Yet Executed):** Confirmed AWS compute target (EC2 vs. ECS), CPU vs. GPU selection (plus potential PyTorch `>=2.13` validation on AWS drivers), TLS termination domain (`ALB` vs. `Nginx`), Cloud Run static egress IP / Cloud NAT configuration if firewall allowlisting is desired, and Secrets Manager / SSM secret wiring.
- **Client-Side Internal Validation Required at Cutover (`Part D4`):** Confirm live HTTPS connection from production Cloud Run Label Studio, run public-image smoke check, mount and test trusted private `best.pt` weights + class mapping (`obstacle: obstacle`) against real private S3 images, review human edit/submit/preservation workflow on internal data, verify rollback cleanly, and resolve top-level repository licensing with legal counsel regarding `GPL-3.0` obligations.
