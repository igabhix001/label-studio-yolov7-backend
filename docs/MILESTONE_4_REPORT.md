# MILESTONE 4 REPORT — Final Release Corrections, AWS Deployment Package & Handoff

## 1. Release & Baseline Metadata

- **Repository:** `https://github.com/igabhix001/label-studio-yolov7-backend` (public visibility unchanged)
- **Branch:** `main`
- **Prior Reviewed Milestone 3 Implementation Commit:** `60f6d15639a887e04bf8a89eaa8aeef00c2263e9` (report `ffaead4`)
- **Milestone 4 Initial Implementation Commit SHA:** `fd2e51831bb1e882fb56cc60a864b6ffad00a251` (initial report `6890de3`)
- **Final Handoff Corrections Implementation Commit SHA:** `c431d8875a9525d4cd0dd6e151f7f7d53c5024eb`
- **Contract Scope:** Inference-only WongKinYiu YOLOv7 backend (`a207844b1ce82d204ab36d87d496728d3d2348e7`) integrated with Label Studio `1.23.0` (`465409e4dab333ca8976da109120b901ea64b3b5`). Zero model training, custom dashboards, or billable AWS infrastructure provisioning implemented.

---

## 2. Targeted Milestone 4 Review Corrections (Part A)

| Review Item | Resolution | Verification | Status |
|---|---|---|---|
| **A1. Implicit-port DNS pinning** | Added `_normalize_port(port, scheme)` (`80` for HTTP, `443` for HTTPS) across `_origin_of`, `_validate_http_target`, `_refresh_access_token`, `fetch_image_bytes`, `_lookup_pinned_ip`, and `_PinnedIPHTTPAdapter.build_connection_pool_key_attributes` in [`backend/image_loader.py`](../backend/image_loader.py). Added `require_pin_fn` (`_is_pin_required`) fail-safe refusing unpinned HTTP connections with `ImageOriginError` while preserving HTTP `Host`, HTTPS TLS `server_hostname` (SNI), `assert_hostname` SAN verification, `verify=True`, redirect validation, metadata blocking, and `trust_env=False`. | Extended [`tests/test_image_loader.py`](../tests/test_image_loader.py) with `test_adapter_pins_implicit_and_explicit_ports_and_fails_without_pin` and `test_actual_adapter_connection_binds_pinned_ip_on_implicit_ports` (`urllib3.util.connection.create_connection` & `HTTPSConnectionPool.urlopen` socket/TLS binding checks). Also executed live implicit-port HTTPS `https://raw.githubusercontent.com/.../bus.jpg` inference via Flask test client, `scripts/smoke_test.py`, and Label Studio `1.23.0` (`5` regions, `HTTP 200`). | **PASS** |
| **A2. Dependency security assessment & release container audit** | Created [`patches/label_studio_ml_semver.patch`](../patches/label_studio_ml_semver.patch) + [`scripts/setup_label_studio_ml.py`](../scripts/setup_label_studio_ml.py) widening upstream `label-studio-ml` metadata `semver~=3.0.2` → `semver>=3.1.3,<4.0` without bypassing pip resolution (`--no-deps` never used), upgraded `semver==3.2.1` and `setuptools==84.2.1` in [`requirements.txt`](../requirements.txt), and preserved `torch==2.7.1` / `torchvision==0.22.1` local CPU/CUDA compatibility (`patches` glob fixed in [`scripts/setup_yolov7.py`](../scripts/setup_yolov7.py)). Audited actual release CPU and GPU containers + host `.venv`. | Inside `label-studio-yolov7-backend:cpu`, `label-studio-yolov7-backend:cu118`, and `.venv`, `pip-audit` reported **`No known vulnerabilities found`** (`pip check` = 0 broken dependencies). Previously detected `semver 3.0.4` (`CVE-2026-140095`) and container `setuptools 79.0.1` (`PYSEC-2026-3447`, `GHSA-xmj3-9gf7-h52w`) are eliminated. Skipped non-PyPI packages and independent OSV findings for `torch==2.7.1` are transparently recorded in Section 5 without suppression. | **PASS (PyTorch escalation documented)** |
| **A3. Final deployment configuration review** | Updated [`_wsgi.py`](../_wsgi.py) (`REQUIRE_BASIC_AUTH` runtime enforcement), [`docker-compose.yml`](../docker-compose.yml) (default loopback `BIND_ADDRESS=127.0.0.1`, `REQUIRE_BASIC_AUTH=true`, `:ro` mounts, non-root `uid=10001`, shared `x-backend-common` anchor, explicit single-service warning for shared port `9090`), [`docker-compose.ls-dev.yml`](../docker-compose.ls-dev.yml) (`DEVELOPMENT ONLY` warning, loopback port binding, single-backend note), and [`.env.example`](../.env.example). | Verified `docker compose build` runs secret-free; `REQUIRE_BASIC_AUTH=true` with empty credentials exits non-zero (`ConfigError`); `backend.healthcheck` succeeds with Basic Auth enabled; `docker compose --profile gpu config --quiet` validates cleanly. | **PASS** |
| **A4. Repository hygiene & licensing** | Audited all 58 tracked files and full Git commit history (`ec1e3a4`, `c8ea57d`, `9b16931`, `60f6d15`, `ffaead4`, `fd2e518`) — zero credentials, private weights, datasets, or confidential client files exist in VCS. Added verbatim license directory [`licenses/`](../licenses/) (`GPL-3.0-YOLOv7.md` & `APACHE-2.0-label-studio-ml-backend.txt`), preserved `/app/licenses/` and `patches/` in [`Dockerfile`](../Dockerfile), updated [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) with complete upstream GPL-3.0/Apache-2.0 notes, patch disclosures, Wikimedia Commons attributions, and explicit escalation of top-level repository licensing. | All Wikimedia Commons outdoor photographs shown in `docs/assets/m3/09..11.png` verified under open redistributable licenses (`Public domain`, `CC BY 4.0`, `CC BY-SA 3.0/4.0`) with full attribution recorded; zero restricted/NC assets committed. Top-level project `LICENSE` intentionally withheld pending client/legal selection under GPL-3.0 compatibility rules. | **PASS** |

### Targeted Final Release Handoff Corrections (`c431d8875a9525d4cd0dd6e151f7f7d53c5024eb`)

| Handoff Finding | Resolution | Verification | Status |
|---|---|---|---|
| **1. Active configuration path** | Updated `.env.example`, `docker-compose.yml`, and `docker-compose.ls-dev.yml` default `MODEL_CONFIG_FILE` to `./configs/model.yaml` (created from `configs/model.example.yaml`), and aligned `README.md`, `INSTALLATION.md`, `CONFIGURATION.md`, `MODEL_REPLACEMENT.md`, and `AWS_DEPLOYMENT.md`. | Isolated clean setup (`cp .env.example .env`, `cp configs/model.example.yaml configs/model.yaml`) started with `yolov7-public-v1`, edited `configs/model.yaml` → `yolov7-tiny-cfg-edit`, recreated container, and verified live `/health` and `/predict` switched model version cleanly. | **PASS** |
| **2. Linux checkpoint permissions** | Fixed `tempfile.mkstemp()` `0o600` behavior in [`scripts/download_public_weights.py`](../scripts/download_public_weights.py) by setting explicit `0o644` atomically before `os.replace()` (plus POSIX dir/file readability warnings); documented least-privilege private checkpoint ownership (`chgrp 10001`, `0750`/`0640`, never `root` container or world-read) across docs. | Verified on real Linux POSIX filesystem inside `python:3.11-slim` under `umask 0o077`: public download got `0o644` readable by `UID/GID 10001`; `0o600` failed cleanly (`PermissionError`); private `root:10001` (`0750`/`0640`) let `10001` read cleanly while blocking unprivileged `nobody` (`PermissionError`). | **PASS** |
| **3. Clean Linux quick-start & smoke-test commands** | Rewrote [`scripts/smoke_test.py`](../scripts/smoke_test.py) using Python standard library only (zero host `requests` needed), changed default `--labels` to `Person,Vehicle`, added `--env-file` & `--health-only` (avoiding shell `.env` export and CLI passwords), removed `<user>`/`<pass>` redirect syntax in `README.md`, added CPU + GPU `docker inspect`/`docker exec ... python -m backend.healthcheck` commands, and added separate `--labels obstacle --min-detections 0` smoke instructions. Also added validated multi-IP connect failover in [`backend/image_loader.py`](../backend/image_loader.py) after observing a timed-out Fastly IP (`185.199.109.133`) from container DNS. | Confirmed `scripts/download_public_weights.py` and `scripts/smoke_test.py` AST-import stdlib modules only; executed both inside bare `python:3.11-slim` (`assert find_spec("requests") is None`) against `yolov7-backend` (CPU) & `yolov7-backend-gpu` (`cuda:0`) via `--env-file .env`, passing HTTPS `bus.jpg` inference cleanly. | **PASS** |
| **4. Correct AWS networking guidance** | Rewrote [`docs/AWS_DEPLOYMENT.md`](../docs/AWS_DEPLOYMENT.md) Sections 1 & 4–5 to contrast **Pattern A** (simplest single EC2 + on-host Nginx/Caddy + `127.0.0.1:9090`), **Pattern B** (ALB requiring VPC private target IP + SG allowlist, never claiming ALB reaches loopback or treating `HTTP 401` as model readiness), and **Pattern C** (ECS on EC2 vs Fargate — clarifying Fargate lacks NVIDIA GPU support). Updated `.env.example`, `CONFIGURATION.md`, `AWS_DEPLOYMENT.md`, and `TROUBLESHOOTING.md` to prefer exact S3 bucket origins in production over broad wildcards. | Reviewed all networking diagrams, port bindings, security controls, and example commands across client docs with zero AWS infrastructure provisioned. | **PASS** |
| **5. GPU wheel index override** | Updated `yolov7-backend-gpu` build args in [`docker-compose.yml`](../docker-compose.yml) to `${GPU_TORCH_INDEX_URL:-${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu118}}` consistently with `TORCH_VERSION` and `TORCHVISION_VERSION`, preserving verified CUDA 11.8 defaults and documenting target driver/GPU validation requirement for overrides. | Validated `docker compose --profile gpu config` defaults to `whl/cu118` and cleanly accepts `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126`. | **PASS** |
| **6. Model replacement checkpoint inspection** | Updated [`docs/MODEL_REPLACEMENT.md`](../docs/MODEL_REPLACEMENT.md) Step 1 to inspect `names` inside the existing container (`docker run --rm --read-only --tmpfs /tmp:size=64M,mode=1777 -v "$(pwd)/models:/models:ro" -e PYTHONPATH=/opt/yolov7 label-studio-yolov7-backend:cpu ...`) requiring zero host PyTorch. | Executed container inspection against mounted `yolov7-tiny.pt` during isolated handoff test (`CHECKPOINT_NAMES_COUNT: 80 SAMPLE: ['person', 'bicycle', 'car', 'motorcycle', 'airplane']`). | **PASS** |
| **7. Release security & licensing assessment** | Retained verified `2.7.1` dev/CUDA11.8 baseline, independently built & tested patched CPU runtime (`torch==2.15.0+cpu`, `torchvision==0.29.1+cpu`) in isolation (`cpu-eval`), preserved all `GPL-3.0`, `Apache-2.0`, and Wikimedia Commons attributions (`licenses/`, `THIRD_PARTY_NOTICES.md`), avoided any claim of vulnerability-free software, and withheld top-level `LICENSE` and repo visibility untouched. | Inside `cpu-eval` (`2.63 GB`): `pip check` clean, `pip-audit` clean for PyPI deps, OSV reported `0` advisories for `torch==2.15.0` & `torchvision==0.29.1`, WSGI `/health`=`200`, `yolov7.pt` inference returned `5` regions (`Vehicle(0.9598), Person(0.9503)...`). Verified commands documented in `INSTALLATION.md`, `AWS_DEPLOYMENT.md`, and `TEST_REPORT.md`. | **PASS** |

---

## 3. Files Created and Modified in Milestone 4 (`fd2e518` & `c431d88` + Report)

- **Modified:**
  - `.env.example`, `.gitignore`, `Dockerfile`, `docker-compose.yml`, `docker-compose.ls-dev.yml`
  - `_wsgi.py`, `backend/image_loader.py`
  - `requirements.txt`, `scripts/download_public_weights.py`, `scripts/setup_yolov7.py`, `scripts/smoke_test.py`, `THIRD_PARTY_NOTICES.md`
  - `tests/test_download_weights.py`, `tests/test_image_loader.py`, `tests/test_service_m2.py`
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

### Independent PyTorch OSV & Patched CPU Evaluation Summary
- **Verified Baseline (`2.7.1`):** Retained across `.venv`, `requirements.txt`, CPU default, and GPU `cu118` (`2.7.1` is the final PyTorch release on CUDA `11.8` compatible with dev NVIDIA Driver `537.70`). OSV (`api.osv.dev`) lists **11 advisories** on `torch==2.7.1` (`0` on `torchvision==0.22.1`). Active mitigations (`ALLOWED_MODEL_DIRS`, Basic Auth, TLS proxy, no untrusted weights or JIT endpoints) remain enforced.
- **Evaluated Patched CPU Build (`2.15.0+cpu` / `0.29.1+cpu`, non-default `cpu-eval`, `2.63 GB`):** Independently built via `--build-arg TORCH_VERSION=2.15.0 --build-arg TORCHVISION_VERSION=0.29.1`. Passed `pip check` (zero conflicts), `pip-audit` (zero known PyPI vulnerabilities; non-PyPI packages skipped transparently), `api.osv.dev` (`0` advisories for `torch==2.15.0` and `torchvision==0.29.1`), WSGI `/health` (`200`), and live `yolov7.pt` inference (`5` regions). Documented for CPU-only AWS hosts and target-host GPU validation (`TORCH_INDEX_URL`, `TORCH_VERSION`, `TORCHVISION_VERSION`). Neither baseline nor evaluated builds are claimed vulnerability-free.

---

## 6. Clean Installation, Regression Tests & Documentation Verification

### D1. Isolated Clean Checkout Installation Test
Executed from a fresh temporary directory (`ls_yolov7_handoff_*`) using bare `python:3.11-slim` (`assert find_spec("requests") is None`, zero third-party host packages):
1. Bare Linux `python3 scripts/download_public_weights.py --weights yolov7.pt yolov7-tiny.pt` → both SHA-256 verified (`75,587,165` and `12,639,769` bytes), plus separate Linux POSIX `umask 0o077` verification proving `0o644` public readability for UID/GID `10001` and least-privilege `root:10001` (`0750`/`0640`) private access enforcement.
2. Container checkpoint inspection (`--read-only`, `PYTHONPATH=/opt/yolov7`) on `/models/yolov7-tiny.pt` → `CHECKPOINT_NAMES_COUNT: 80 SAMPLE: ['person', 'bicycle', 'car', 'motorcycle', 'airplane']`.
3. `cp .env.example .env && cp configs/model.example.yaml configs/model.yaml` → `docker compose up -d yolov7-backend` (`healthy`, `docker exec ... backend.healthcheck` exit `0`) → bare-Python `scripts/smoke_test.py --env-file .env --url http://127.0.0.1:9090 --min-detections 4` (`yolov7-public-v1`, `5` regions `Vehicle(0.96), Person(0.95)...` via HTTPS `bus.jpg`).
4. Edited `configs/model.yaml` (`yolov7-tiny.pt` / `yolov7-tiny-cfg-edit`) + `docker compose up -d --force-recreate yolov7-backend` → bare-Python `smoke_test.py` reported `model_version=yolov7-tiny-cfg-edit` (`5` regions).
5. Rollback (`configs/model.yaml` → `yolov7.pt` / `yolov7-public-v1-rollback`) + `--force-recreate` → `smoke_test.py` reported `model_version=yolov7-public-v1-rollback` (`5` regions).
6. GPU switch (`docker compose stop yolov7-backend && docker compose --profile gpu up -d yolov7-backend-gpu`) → `healthy`, `backend.healthcheck` exit `0`, bare-Python `smoke_test.py` reported `device=cuda:0` (`5` regions). Validated `TORCH_INDEX_URL=...cu126 docker compose --profile gpu config` overrides cleanly.
7. Earlier isolated Label Studio `1.23.0` integration stack (`docker-compose.ls-dev.yml`) → connected natively via `/api/ml/` (`state=CO`), retrieved `5` detections on `bus.jpg` (`score=0.9036`), tore down cleanly (`down -v`).

### Measured Container Resources & Latency Summary
- **CPU Container (`label-studio-yolov7-backend:cpu`):** Image size `2.47 GB`, runtime RAM after inference `720.3 MiB`.
- **Evaluated Patched CPU Container (`label-studio-yolov7-backend:cpu-eval`, `2.15.0+cpu`):** Image size `2.63 GB` (removed locally after validation).
- **GPU Container (`label-studio-yolov7-backend:cu118`):** Image size `10.0 GB`, runtime container RAM `4.751 GiB`, GPU VRAM `1680 MiB / 4096 MiB` (`RTX 3050`, Driver `537.70`).

### D2. Final Automated Regression Results
Command: `.\.venv\Scripts\python.exe -m pytest -v tests/`
- **Result:** **`62 passed, 0 failed, 0 skipped`** in `101.57s` (including new `test_multi_ip_failover_uses_validated_pins_and_rejects_mixed_private_dns`, `test_smoke_test_stdlib_env_file_and_person_vehicle_defaults`, `0o644` POSIX mode check, implicit/explicit DNS pinning, and `REQUIRE_BASIC_AUTH=true` tests).

### D3. Automated Documentation Verification
Verified mechanically after all edits (`MD_LINK_CHECK_OK` / `STDLIB_ONLY_OK` / `ALL_CHECKS_EXIT=0`):
- All `13` Markdown files (`README.md`, `THIRD_PARTY_NOTICES.md`, `docs/*.md`) contain `0` broken links or image paths.
- `configs/model.example.yaml` and all `4` documented YAML snippets validate cleanly via `backend.config.load_config`.
- AST scan confirms `scripts/download_public_weights.py` and `scripts/smoke_test.py` import Python standard-library modules only; all `5` helper scripts return `--help` exit `0`.
- Both `docker-compose.yml` and `docker-compose.ls-dev.yml` pass `docker compose ... --profile gpu config --quiet`.
- `pip check` passes with `0` errors; `pip-audit` passes on audited PyPI packages with skipped local/non-PyPI dependencies disclosed transparently.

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
| 9 | Automated tests | `tests/*.py` (`62` passing tests) + `scripts/smoke_test.py` | **Delivered** |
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
