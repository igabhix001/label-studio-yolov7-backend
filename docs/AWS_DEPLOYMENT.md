# AWS Deployment Package & Operational Guide

This document defines the portable AWS deployment architecture and operating procedures for the Label Studio YOLOv7 ML backend.

> **Deployment & Confirmation Notice:** AWS is the confirmed hosting platform, while the exact AWS compute service (for example, EC2 vs. ECS) and CPU/GPU selection remain pending client confirmation. No billable AWS resources have been provisioned. Section 2 provides a **service-agnostic Docker procedure**, Section 3 gives a **provisional EC2 deployment walkthrough (marked as an unverified target assumption)**, and Section 6 lists the remaining inputs needed to lock production configuration.

---

## 1. Cross-Cloud Architecture

Based on the client's prior architecture (Label Studio on Google Cloud Run + Cloud SQL PostgreSQL, and image storage in AWS S3), the ML backend operates independently on AWS with no direct database connection to Label Studio:

```text
+-----------------------------------+        HTTPS (TLS 1.2+)        +---------------------------------------+
|   Google Cloud Run                |   + HTTP Basic Auth            |   AWS VPC / Compute Host              |
|   Label Studio 1.23.0             | -----------------------------> |   HTTPS Reverse Proxy / ALB (:443)    |
|   (PostgreSQL Cloud SQL state)    |                                |     └─> 127.0.0.1:9090                |
+-----------------------------------+                                |         YOLOv7 Container (non-root)   |
        ▲                                                            |         - /models:ro   (trusted .pt)  |
        │ 1. Fetch media/presign URL (LS PAT / Legacy Token)         |         - /app/config/model.yaml:ro     |
        +------------------------------------------------------------+         └─ 2. Fetch presigned S3 object |
                                                                                   (LS auth stripped on hop)   |
                                                                                      ▼                        |
                                                                             +--------------------------+      |
                                                                             | AWS S3 Bucket(s)         | <----+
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

# Build CPU image OR GPU image (no secrets required at build time)
docker compose build yolov7-backend
# OR for CUDA 11.8 GPU hosts:
# docker compose --profile gpu build yolov7-backend-gpu
```

*(If deploying to ECS, tag and push the chosen image to a private Amazon ECR repository instead of building directly on every node.)*

### Step 3 — Prepare Model Weights (`./models`)

For initial verification using public weights:

```bash
python3 scripts/download_public_weights.py --weights yolov7.pt yolov7-tiny.pt
```

For production, place your operator-approved custom YOLOv7 `.pt` checkpoint in `./models/` (e.g., `models/best.pt`, `chmod 644 models/*.pt`). Never bake private weights or `.env` files into container images.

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
- `BIND_ADDRESS=127.0.0.1` and `PORT=9090` (never expose port `9090` directly to `0.0.0.0` without TLS termination and firewall allowlisting)
- `MODEL_CONFIG_FILE=./configs/model.yaml`
- `ML_SERVER_BASIC_AUTH_USER` & `ML_SERVER_BASIC_AUTH_PASS` (**required** because `docker-compose.yml` sets `REQUIRE_BASIC_AUTH=true`)
- `LABEL_STUDIO_URL` (external HTTPS URL of your Cloud Run Label Studio server)
- `LABEL_STUDIO_API_KEY` (Personal Access Token JWT refresh token or approved Legacy Token)
- `IMAGE_ALLOWED_ORIGINS` (comma-separated bucket endpoints, e.g. `https://<bucket>.s3.<region>.amazonaws.com,https://*.s3.<region>.amazonaws.com`)

> On AWS ECS or managed EC2 instances, prefer injecting `ML_SERVER_BASIC_AUTH_*` and `LABEL_STUDIO_API_KEY` from **AWS Secrets Manager** or **AWS Systems Manager Parameter Store (SecureString)** at container start instead of long-lived plaintext `.env` files.

### Step 6 — Start ONE Container Service & Verify Health

```bash
# Start CPU service:
docker compose up -d yolov7-backend

# OR start GPU service (do not start both on port 9090 simultaneously):
# docker compose --profile gpu up -d yolov7-backend-gpu

# Wait ~30s for model initialization, then confirm health:
docker inspect -f '{{.State.Health.Status}}' label-studio-yolov7-backend
curl -fsS -u "${ML_SERVER_BASIC_AUTH_USER}:${ML_SERVER_BASIC_AUTH_PASS}" \
  http://127.0.0.1:9090/health
```

Run the public-image smoke test before wiring production data:

```bash
python3 scripts/smoke_test.py \
  --url http://127.0.0.1:9090 \
  --auth-user "${ML_SERVER_BASIC_AUTH_USER}" \
  --auth-pass "${ML_SERVER_BASIC_AUTH_PASS}" \
  --labels "obstacle" \
  --min-detections 0
```

*(Or use `--min-detections 4 --labels Person,Vehicle` when testing `configs/model.example.yaml` + `yolov7.pt`.)*

---

## 4. Provisional Amazon EC2 Example *(Pending Target Confirmation)*

**Assumptions:** Single Ubuntu 22.04/24.04 EC2 instance (`g4dn.xlarge` for GPU or `c6i.large` for CPU) inside an AWS VPC behind either an AWS Application Load Balancer (HTTPS `:443` listener with ACM certificate) or an on-host Nginx/Caddy TLS reverse proxy forwarding locally to `127.0.0.1:9090`.

1. **TLS Termination (Nginx reverse proxy example on EC2 host):**
   - Terminate TLS `443` cleanly with your organization's domain certificate (ACM on ALB, or Let's Encrypt/internal CA on Nginx) and proxy `/` → `http://127.0.0.1:9090`.
   - Set `proxy_read_timeout 120s;` (matching Gunicorn `--timeout 120`) and forward the `Authorization` header unchanged so Basic Auth validation succeeds at the container.
2. **Container Runtime Operation Commands:**
   ```bash
   # View sanitized logs (never echoes query signatures or auth headers):
   docker logs --tail 100 -f label-studio-yolov7-backend

   # Reload updated config or restart:
   docker compose up -d --force-recreate yolov7-backend

   # Clean stop:
   docker compose stop yolov7-backend
   ```
3. **Model Replacement & Rollback:** Follow [`docs/MODEL_REPLACEMENT.md`](./MODEL_REPLACEMENT.md) (`./models/` copy → update `configs/model.yaml` → bump `model.version` → restart → verify `/health` and internal predictions).

---

## 5. Cross-Cloud Networking, Firewall & Security Checklist (Cloud Run ↔ AWS)

1. **HTTPS Mandatory:** Label Studio (`Cloud Run`) must connect to the AWS backend strictly over HTTPS (`443`) using a valid TLS certificate matching the configured backend hostname. Do not serve unauthenticated or plain HTTP inference endpoints on public IPs.
2. **Backend Authentication Mandatory:** Enable and keep `REQUIRE_BASIC_AUTH=true` in production (`docker-compose.yml` default), matching the Basic Auth credentials configured inside Label Studio **Settings → Model**.
3. **Google Cloud Run Egress IP Behavior:**
   - **Important:** Google Cloud Run services do **not** have a fixed outbound IP address by default.
   - If your security policy requires locking the AWS Security Group / WAF inbound rule (`TCP 443`) to a static source IP instead of relying solely on HTTPS + strong Basic Auth + rate limiting, your Google Cloud team must route Cloud Run egress through a **Serverless VPC Access connector + Cloud NAT with a reserved static external IP** (or an approved VPN / interconnect).
   - Keep host port `9090` closed in AWS Security Groups whenever TLS terminates at an ALB or host Nginx reverse proxy (`BIND_ADDRESS=127.0.0.1`).
4. **Outbound Connectivity from AWS Backend Container:**
   - Outbound `TCP 443` (HTTPS) to your Label Studio Cloud Run domain (for PAT `/api/token/refresh/`, `/data/upload/...`, and `/tasks/{id}/presign/`).
   - Outbound `TCP 443` (HTTPS) to your approved AWS S3 endpoints (`s3.<region>.amazonaws.com` / bucket virtual-hosted endpoints) or via VPC S3 Gateway Endpoint if routing S3 privately inside AWS.
   - Direct DNS resolution from inside the container (`trust_env=False` ignores ambient `HTTP_PROXY`/`HTTPS_PROXY` env vars; HTTPS origins must resolve to public IPs—or S3 VPC endpoint IPs if explicitly allowlisted—not `169.254.169.254` or unconfigured private CIDRs).

---

## 6. Pending Client Confirmations Needed for Final Production Sign-Off

Confirm the following internal deployment decisions with your AWS/DevOps lead prior to cutover:

1. **AWS Compute Target:** Standalone EC2 instance vs. ECS (Fargate/EC2) + private ECR registry.
2. **Compute Type:** CPU-only vs. NVIDIA GPU (`g4dn` / newer driver family, determining whether `TORCH_VERSION=2.7.1+cu118` or a newer PyTorch `>=2.13` wheel set should be built).
3. **HTTPS Domain & Certificate Method:** AWS ALB + ACM vs. host Nginx/Caddy reverse proxy, and whether Cloud Run static egress IP (Cloud NAT) allowlisting will be enforced.
4. **Secret Management Integration:** AWS Secrets Manager / SSM vs. hardened root-owned `.env` file.
5. **Private Checkpoint & Mapping Confirmation:** Exact `model.names` in your private YOLOv7 checkpoint (e.g., `obstacle`), production `image_size`, and target bucket `IMAGE_ALLOWED_ORIGINS`.
