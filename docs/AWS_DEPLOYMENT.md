# AWS Deployment Package & Operational Guide

This document defines the portable AWS deployment architecture and operating procedures for the Label Studio YOLOv7 ML backend.

> **Deployment & Confirmation Notice:** AWS is the confirmed hosting platform, while the exact AWS compute service (for example, standalone EC2 vs. ECS) and CPU/GPU selection remain pending client confirmation. No billable AWS resources have been provisioned. Section 3 provides a **service-agnostic Docker procedure**, Section 4 contrasts the **provisional standalone EC2 walkthrough (simplest recommended baseline)** with **AWS ALB** and **Amazon ECS** networking/health considerations, and Section 6 lists the remaining inputs needed to lock production configuration.

---

## 1. Cross-Cloud Architecture

Based on the client's prior architecture (Label Studio on Google Cloud Run + Cloud SQL PostgreSQL, and image storage in AWS S3), the ML backend operates independently on AWS with no direct database connection to Label Studio:

```text
+-----------------------------------+        HTTPS (TLS 1.2+)        +---------------------------------------+
|   Google Cloud Run                |   + HTTP Basic Auth            |   AWS EC2 / Compute Target            |
|   Label Studio 1.23.0             | -----------------------------> |   TLS Proxy (Host Nginx/Caddy or ALB) |
|   (PostgreSQL Cloud SQL state)    |                                |     └─> Container :9090 (non-root)    |
+-----------------------------------+                                |         (127.0.0.1 for host proxy;    |
        ▲                                                            |          private VPC IP for external   |
        │ 1. Fetch media/presign URL (LS PAT / Legacy Token)         |          ALB; SG-restricted)          |
        +------------------------------------------------------------+         - /models:ro   (trusted .pt)  |
                                                                               - /app/config/model.yaml:ro     |
                                                                               └─ 2. Fetch presigned S3 object |
                                                                                  (LS auth stripped on hop)    |
                                                                                     ▼                         |
                                                                             +--------------------------+      |
                                                                             | Exact Approved S3 Bucket | <----+
                                                                             +--------------------------+
```

- **Stateless Design:** Annotation state stays exclusively in Label Studio; the backend decodes images in memory and returns bounding-box predictions synchronously.
- **Zero Persistent Image Storage:** Task images never persist to container disk (`read_only: true`, `/tmp` tmpfs holds only runtime fontconfig/TorchScript/SDK SQLite metadata cache).

---

## 2. Resource Requirements & Hardware Measurements

### Measured Local Container Resource Usage (`docker stats` & `docker images`)

| Profile | Image Disk Size | Container RAM After `yolov7.pt` Load & Inference | GPU VRAM Usage (`yolov7.pt`) | Local Tested Target |
|---|---|---|---|---|
| **CPU** (`label-studio-yolov7-backend:cpu`) | `2.47 GB` | `720.3 MiB` | N/A | Linux container (CPU FP32, 1 worker, 1 thread) |
| **GPU** (`label-studio-yolov7-backend:cu118`) | `10.0 GB` | `4.751 GiB` | `1680 MiB` | `RTX 3050` (4096 MiB VRAM, Driver `537.70`, `device=cuda:0`, FP32) |

### Recommended Provisional Minimum AWS Sizing (Unverified Assumption)

- **Host OS & Architecture:** Linux `x86_64` (`linux/amd64`), e.g., **Ubuntu 22.04/24.04 LTS** or **Amazon Linux 2023**.
- **CPU Deployment (Provisional Minimum):** `>= 2 vCPU`, `>= 4 GB RAM` (e.g., `c6i.large` or `m6i.large` class), `>= 25 GB` gp3 EBS root volume. *(Measured single-worker inference is ~314–407 ms/image for `yolov7.pt` on local Ryzen 5 CPU; actual AWS CPU latency depends on selected vCPU class.)*
- **GPU Deployment (Provisional Minimum):** `>= 4 vCPU`, `>= 16 GB RAM`, `>= 40 GB` gp3 EBS volume, NVIDIA GPU with `>= 4 GB VRAM` (commonly `16 GB T4` on AWS `g4dn.xlarge`), NVIDIA Driver (`>=520` for bundled `cu118`, or upgrade `TORCH_*` build-args for newer drivers) + **NVIDIA Container Toolkit**.

*(No throughput or SLA concurrency guarantees are implied before load-testing on the confirmed AWS instance type; default `WORKERS=1`, `THREADS=1` intentionally prevents duplicating model weights in RAM/VRAM.)*

---

## 3. Portable Docker Deployment Procedure (Generic Linux / AWS Host)

Steps below work consistently on any Linux Docker host (standalone EC2, or adapted as a container task definition for ECS after pushing to Amazon ECR):

### Step 1 — Host & Runtime Prerequisites

1. Install Docker Engine + Docker Compose v2 (`docker compose version`).
2. *(GPU only)* Install the host NVIDIA Driver, NVIDIA Container Toolkit, and verify:
   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
   ```

### Step 2 — Obtain Source Code & Build Image

```bash
git clone https://github.com/igabhix001/label-studio-yolov7-backend.git
cd label-studio-yolov7-backend

# Build CPU image (verified default 2.7.1+cpu) OR GPU image (no secrets required at build time)
docker compose build yolov7-backend

# Optional verified patched CPU runtime build (0 OSV advisories on torch/torchvision):
# TORCH_VERSION=2.15.0 TORCHVISION_VERSION=0.29.1 \
#   docker compose build yolov7-backend

# OR for CUDA 11.8 GPU hosts (verified baseline):
# docker compose --profile gpu build yolov7-backend-gpu

# OR override CUDA wheel index & PyTorch versions consistently for newer AWS GPUs/drivers
# (requires validating pip check + smoke test on the target driver/GPU):
# TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 \
#   TORCH_VERSION=<version> TORCHVISION_VERSION=<version> \
#   docker compose --profile gpu build yolov7-backend-gpu
```

*(If deploying to ECS, tag and push the chosen image to a private Amazon ECR repository instead of building directly on every node.)*

### Step 3 — Prepare Model Weights (`./models`)

For initial verification using public weights (sets `0644` atomically so non-root UID/GID `10001` can read them):

```bash
python3 scripts/download_public_weights.py --weights yolov7.pt yolov7-tiny.pt
```

For production custom checkpoints (`best.pt`), do **not** run the container as `root` and do **not** leave proprietary weights world-readable (`chmod 644` / `777`) on shared hosts. Place `best.pt` in `./models/` and restrict ownership/permissions to container GID `10001` alongside read-only mounts:

```bash
sudo chgrp 10001 models models/best.pt
sudo chmod 0750 models
sudo chmod 0640 models/best.pt
```

Never bake private weights or `.env` files into container images.

### Step 4 — Prepare External YAML Configuration (`configs/model.yaml`)

```bash
cp configs/model.example.yaml configs/model.yaml
```

Edit `configs/model.yaml` for your weights, unique version tag, device (`auto`, `cpu`, or `cuda:0`), thresholds, and class mapping (for example, `obstacle: obstacle`). Full schema reference: [`docs/CONFIGURATION.md`](./CONFIGURATION.md).

### Step 5 — Configure Secrets & Environment Variables (`.env` or AWS Secrets Manager)

```bash
cp .env.example .env
chmod 600 .env
```

Set at minimum:
- `BIND_ADDRESS=127.0.0.1` and `PORT=9090` for **Pattern A** (on-host Nginx/Caddy reverse proxy). Do **not** expose `0.0.0.0:9090` without TLS and strict VPC Security Group rules. (For external **ALB** routing in **Pattern B**, `BIND_ADDRESS` must instead be the EC2 private VPC IP, restricted strictly to the ALB Security Group.)
- `MODEL_CONFIG_FILE=./configs/model.yaml` (matches `.env.example` default and Step 4)
- `ML_SERVER_BASIC_AUTH_USER` & `ML_SERVER_BASIC_AUTH_PASS` (**required** because `docker-compose.yml` sets `REQUIRE_BASIC_AUTH=true`)
- `LABEL_STUDIO_URL` (external HTTPS URL of your Cloud Run Label Studio server)
- `LABEL_STUDIO_API_KEY` (Personal Access Token JWT refresh token or approved Legacy Token)
- `IMAGE_ALLOWED_ORIGINS`: Prefer **exact approved S3 bucket origin(s)** in production (e.g., `https://<your-exact-bucket>.s3.<region>.amazonaws.com`) rather than broad wildcards like `https://*.s3.amazonaws.com`

> On AWS ECS or managed EC2 instances, prefer injecting `ML_SERVER_BASIC_AUTH_*` and `LABEL_STUDIO_API_KEY` from **AWS Secrets Manager** or **AWS Systems Manager Parameter Store (SecureString)** at container start instead of long-lived plaintext `.env` files.

### Step 6 — Start ONE Container Service & Verify Health

```bash
# Start CPU service:
docker compose up -d yolov7-backend

# OR start GPU service (do not start both on port 9090 simultaneously):
# docker compose --profile gpu up -d yolov7-backend-gpu

# Wait ~30s for model initialization, then confirm health cleanly (CPU vs GPU):
# CPU:
docker inspect -f '{{.State.Health.Status}}' label-studio-yolov7-backend
docker exec label-studio-yolov7-backend python -m backend.healthcheck

# OR GPU:
# docker inspect -f '{{.State.Health.Status}}' label-studio-yolov7-backend-gpu
# docker exec label-studio-yolov7-backend-gpu python -m backend.healthcheck
```

Run public or custom smoke verification using [`scripts/smoke_test.py`](../scripts/smoke_test.py) (uses Python 3 stdlib only + `--env-file .env`, avoiding plaintext CLI passwords):

```bash
# 1) Public baseline (configs/model.yaml using yolov7.pt + default Person,Vehicle mapping):
python3 scripts/smoke_test.py --env-file .env --url http://127.0.0.1:9090 --min-detections 4

# 2) Custom private obstacle model (label_mapping: { obstacle: obstacle }):
#    - bus.jpg schema/readiness check (0 detections acceptable for non-COCO obstacle classes):
python3 scripts/smoke_test.py --env-file .env --url http://127.0.0.1:9090 --labels obstacle --min-detections 0
#    - Internal obstacle validation image (expect >=1 obstacle box):
python3 scripts/smoke_test.py --env-file .env --url http://127.0.0.1:9090 --labels obstacle --image https://<approved-internal-test-image> --min-detections 1
```

---

## 4. AWS Target Patterns *(Pending Client Confirmation)*

Choose the architecture matching your confirmed AWS compute target (no AWS infrastructure has been provisioned):

### Pattern A — Standalone EC2 + On-Host Nginx/Caddy Reverse Proxy *(Simplest Provisional Baseline)*

Recommended when deploying onto a single Ubuntu `22.04/24.04` EC2 instance (`c6i.large` CPU or `g4dn.xlarge` GPU):

1. **Loopback Container Binding:** Keep `BIND_ADDRESS=127.0.0.1` and `PORT=9090` so port `9090` is unreachable outside the host even without relying on Security Group rules alone.
2. **On-Host TLS Termination:** Install Nginx or Caddy on the EC2 host to terminate TLS `443` (Let's Encrypt or internal CA certificate) and proxy `/` → `http://127.0.0.1:9090`:
   - Set `proxy_read_timeout 120s;` (matching Gunicorn `--timeout 120`).
   - Forward the `Authorization` header unchanged so HTTP Basic Auth validation reaches `_wsgi.py`.
3. **True Readiness Verification:** Docker's internal `HEALTHCHECK` (`python -m backend.healthcheck`) connects locally with `ML_SERVER_BASIC_AUTH_*` and confirms `/health` returns HTTP `200` with `"ready": true`. External uptime checks should run authenticated probes (e.g., `smoke_test.py --health-only` or authenticated synthetic monitor), not unauthenticated requests.
4. **Day-2 Container Operations:**
   ```bash
   # View sanitized logs (CPU or GPU container name):
   docker logs --tail 100 -f label-studio-yolov7-backend
   # docker logs --tail 100 -f label-studio-yolov7-backend-gpu

   # Reload updated configs/model.yaml or swap weights:
   docker compose up -d --force-recreate yolov7-backend

   # Clean stop:
   docker compose stop yolov7-backend
   ```

### Pattern B — AWS Application Load Balancer (ALB) Fronting Private EC2/ECS Targets

If terminating HTTPS (`443`) on an AWS ALB (ACM certificate) instead of an on-host proxy:

1. **Reachable Private Target Required:** An external AWS ALB **cannot** reach a container bound only to `127.0.0.1` loopback on an EC2 instance. You must either:
   - Configure the backend (or an on-host Nginx sidecar on EC2) to listen on the instance's **private VPC IP** (`BIND_ADDRESS=<ec2-private-ip>`, or ECS `awsvpc` task ENI IP), **and**
   - Restrict the EC2/task Security Group so inbound traffic on port `9090` (or sidecar proxy port) is accepted **only from the ALB Security Group ID** (never `0.0.0.0/0`).
2. **Health Checks vs. Basic Auth (`REQUIRE_BASIC_AUTH=true`):**
   - Keep `/predict`, `/setup`, and `/health` protected by HTTP Basic Auth.
   - Standard AWS ALB Target Group HTTP health checks do **not** send custom Basic Auth headers and therefore receive `HTTP 401` if pointed directly at `/health`.
   - **Never treat `HTTP 401` as evidence of model readiness** (`401` only proves HTTP auth rejected the request—even if weights failed or readiness is degraded) and **never weaken authentication on prediction endpoints**. Either pair the ALB with an on-host EC2 reverse proxy forwarding authenticated checks cleanly / container-level `HEALTHCHECK` + authenticated synthetic monitoring, or finalize the ALB health-check design once target infrastructure is approved.

### Pattern C — Amazon ECS *(Pending Confirmation — Note GPU Fargate Constraint)*

If deploying via Amazon ECS + private Amazon ECR:

- **Launch Type Constraint (CPU vs. GPU):**
  - **AWS Fargate supports CPU-only tasks (`yolov7-backend`) ONLY.** **AWS Fargate does NOT support the NVIDIA GPU execution / NVIDIA Container Toolkit configuration required by `yolov7-backend-gpu`.**
  - **GPU deployments require ECS on EC2** using a GPU-optimized ECS AMI and GPU instance type (e.g., `g4dn.xlarge`).
- **Task & Network Architecture:** Run tasks in private subnets (`awsvpc` mode, `PORT=9090`), inject `ML_SERVER_BASIC_AUTH_*` and `LABEL_STUDIO_API_KEY` through ECS `secrets` backed by **AWS Secrets Manager / SSM Parameter Store**, mount `./models` and `configs/model.yaml` read-only via EFS/EBS, run as `10001:10001` with read-only root filesystem (`/tmp` writable scratch), and rely on the image's built-in authenticated `HEALTHCHECK` (`python -m backend.healthcheck`) for ECS container health (`essential: true`).

---

## 5. Cross-Cloud Networking, Firewall & Security Checklist (Cloud Run ↔ AWS)

1. **HTTPS Mandatory:** Label Studio (`Cloud Run`) must connect to the AWS backend strictly over HTTPS (`443`) using a valid TLS certificate matching the configured backend hostname. Do not serve unauthenticated or plain HTTP inference endpoints on public IPs.
2. **Backend Authentication Mandatory:** Keep `REQUIRE_BASIC_AUTH=true` enabled in production (`docker-compose.yml` default), matching the Basic Auth credentials configured inside Label Studio **Settings → Model**.
3. **Google Cloud Run Egress IP Behavior:**
   - **Important:** Google Cloud Run services do **not** have a fixed outbound IP address by default.
   - If your security policy requires locking the AWS Security Group / WAF inbound rule (`TCP 443`) to a static source IP instead of relying solely on HTTPS + strong Basic Auth + rate limiting, your Google Cloud team must route Cloud Run egress through a **Serverless VPC Access connector + Cloud NAT with a reserved static external IP** (or an approved VPN / interconnect).
   - Keep host port `9090` closed to public ingress whenever TLS terminates at an on-host proxy (`BIND_ADDRESS=127.0.0.1`) or private ALB target (`BIND_ADDRESS=<private-vpc-ip>`).
4. **Outbound Connectivity & Exact S3 Origins:**
   - Outbound `TCP 443` (HTTPS) to your Label Studio Cloud Run domain (for PAT `/api/token/refresh/`, `/data/upload/...`, and `/tasks/{id}/presign/`).
   - Outbound `TCP 443` (HTTPS) to your approved AWS S3 bucket endpoint (prefer exact `https://<your-exact-bucket>.s3.<region>.amazonaws.com` in `IMAGE_ALLOWED_ORIGINS`, not broad `https://*.s3...` wildcards) or via an allowlisted VPC S3 Gateway Endpoint.
   - Direct DNS resolution per hop (`_PinnedIPHTTPAdapter`, `trust_env=False` ignores ambient `HTTP_PROXY`/`HTTPS_PROXY` env vars; HTTPS origins must resolve to public IPs—or explicitly allowlisted local/private endpoint hosts—and never metadata CIDRs like `169.254.169.254`).

---

## 6. Pending Client Confirmations Needed for Final Production Sign-Off

Confirm the following internal deployment decisions with your AWS/DevOps lead prior to cutover:

1. **AWS Compute Target:** Standalone EC2 instance vs. ECS (Fargate/EC2) + private ECR registry.
2. **Compute Type:** CPU-only vs. NVIDIA GPU (`g4dn` / newer driver family, determining whether `TORCH_VERSION=2.7.1+cu118` or a newer PyTorch `>=2.13` wheel set should be built).
3. **HTTPS Domain & Certificate Method:** AWS ALB + ACM vs. host Nginx/Caddy reverse proxy, and whether Cloud Run static egress IP (Cloud NAT) allowlisting will be enforced.
4. **Secret Management Integration:** AWS Secrets Manager / SSM vs. hardened root-owned `.env` file.
5. **Private Checkpoint & Mapping Confirmation:** Exact `model.names` in your private YOLOv7 checkpoint (e.g., `obstacle`), production `image_size`, and target bucket `IMAGE_ALLOWED_ORIGINS`.
