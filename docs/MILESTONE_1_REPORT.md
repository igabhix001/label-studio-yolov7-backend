# Milestone 1 Completion Report — YOLOv7 Inference Setup

## 1. Environment Assessment

- **OS:** Microsoft Windows 11 Pro (`10.0.26300`, 64-bit)
- **CPU:** AMD Ryzen 5 6600H with Radeon Graphics (6 cores, 12 logical processors)
- **System RAM:** 16 GB (`16,312,721,408` bytes)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM)
- **NVIDIA Driver / CUDA:** Driver `537.70` (driver CUDA `12.2`; local `nvcc` not installed; PyTorch CUDA `12.1` runtime wheels verified)
- **Python Environment:** `Python 3.11.7` in `.venv` (chosen over Python 3.10 because pinned `HumanSignal/label-studio-ml-backend` specifies `python_requires=">=3.11"`)
- **Docker / WSL2:** Docker `29.8.2` (Docker Desktop, Linux containers, `nvidia` runtime available); WSL2 `Ubuntu-24.04` available

## 2. Upstream Revisions & Public Checkpoints

- **Official YOLOv7 Source:** `https://github.com/WongKinYiu/yolov7.git`
  - **Pinned Commit:** `a207844b1ce82d204ab36d87d496728d3d2348e7`
  - **Setup Script:** `scripts/setup_yolov7.py` (clones/checks out into `third_party/yolov7`, verified SHA)
- **Label Studio ML Backend SDK:** `https://github.com/HumanSignal/label-studio-ml-backend.git`
  - **Pinned Commit:** `465409e4dab333ca8976da109120b901ea64b3b5` (`label-studio-ml==2.0.1.dev0`, `label-studio-sdk==2.1.6`)
- **Public Pretrained Checkpoints (`scripts/download_public_weights.py`):**
  - `yolov7.pt`: `https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt` (`75,587,165` bytes, `sha256=d1ac3c74eb96a3eec77949c0f37a06bc272756606ff011d9353f7abff4e0c71d`)
  - `yolov7-tiny.pt`: `https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt` (`12,639,769` bytes, `sha256=0fa1423606133c06362ec716029dade1169d5631e83195b75d8efa66d2ee0b77`)

## 3. Pinned Dependency Strategy & Compatibility Findings

Key resolved runtime pins (verified via `pip check` with zero broken requirements):

- `torch==2.5.1` + `torchvision==0.20.1` (`+cu121` locally)
- `numpy==2.2.6`, `opencv-python-headless==4.12.0.88`, `pillow==13.0.0`, `PyYAML==6.0.4`
- `scipy==1.17.1`, `pandas==2.3.3`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `tqdm==4.70.1`, `requests==2.34.2`
- `label-studio-ml @ git+https://github.com/HumanSignal/label-studio-ml-backend.git@465409e4dab333ca8976da109120b901ea64b3b5`
- `label-studio-sdk==2.1.6`, `Flask==3.1.3`, `semver==3.0.4`, `colorama==0.4.6`

### Compatibility Risks & Mitigations

1. **NumPy 2.x vs older PyTorch:** `label-studio-sdk>=2.0.18` requires `numpy>=2.2,<3.0.0` and `opencv-python-headless>=4.12.0`. PyTorch `2.1.x` does not support NumPy 2.x. Pinning `torch==2.5.1` resolves NumPy `2.2.6` compatibility cleanly while remaining compatible with existing `torch 2.1.0`-trained YOLOv7 checkpoints.
2. **`torch.load` serialization (`weights_only`):** Upstream `third_party/yolov7/models/experimental.py` calls `torch.load(w, map_location=map_location)` without `weights_only`. PyTorch `2.6+` flips the default to `weights_only=True`, which rejects pickled `models.yolo.Model` checkpoints. Pinning `torch==2.5.1` preserves unmodified upstream behavior (emitting a `FutureWarning`), while our module restricts loading strictly to existing local operator-configured checkpoint files (never disabling security globally or downloading arbitrary URLs at inference time).
3. **`IDetect.fuse()` non-leaf gradient issue:** Upstream `attempt_load()` runs `model.fuse()`, whose `IDetect.fuse()` mutates `m.weight`/`m.bias` in place. Calling `param.requires_grad_(False)` afterward raises `RuntimeError` unless `attempt_load()` executes inside `with torch.no_grad():`. Handled cleanly in `backend/inference.py` without modifying upstream YOLOv7 files.
4. **`select_device('cpu')` env mutation & `attempt_download`:** Upstream `select_device('cpu')` mutates `CUDA_VISIBLE_DEVICES='-1'` process-wide, and `attempt_load` falls back to `attempt_download`. `backend/inference.py` implements side-effect-free `resolve_device()` and validates checkpoint file existence before calling `attempt_load`.
5. **Removed `np.int` in `yolov7/utils/datasets.py:1286`:** Occurs only inside `extract_boxes()` (dataset export helper), unused in inference. Not triggered in Milestone 1 inference or `detect.py`.
6. **`torch.meshgrid` UserWarning:** Upstream `models/yolo.py` calls `torch.meshgrid` without explicit `indexing=`; defaults to `'ij'` in PyTorch 2.5.1 (harmless warning).

## 4. Minimal Milestone 1 Repository Structure

- `backend/__init__.py`
- `backend/inference.py` — Reusable `YOLOv7Detector`, `Detection`, `InferenceResult`, `load_image_bgr`, `resolve_device`
- `scripts/setup_yolov7.py` — Fetches and verifies pinned `WongKinYiu/yolov7` commit
- `scripts/download_public_weights.py` — Downloads and SHA-256 verifies official public weights
- `scripts/verify_milestone1.py` — Smoke runner across public images on CPU and CUDA
- `tests/test_inference_m1.py` — Unit & integration tests (including upstream `detect.py` parity check)
- `models/.gitkeep`, `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `THIRD_PARTY_NOTICES.md`, `.gitignore`

## 5. Commands Executed & Observed Outputs

1. **Setup & weights:**
   - `.\.venv\Scripts\python.exe scripts/setup_yolov7.py` -> Verified `a207844b1ce82d204ab36d87d496728d3d2348e7`
   - `.\.venv\Scripts\python.exe scripts/download_public_weights.py --weights yolov7-tiny.pt yolov7.pt` -> Downloaded and verified SHA-256 hashes
2. **Official `detect.py` baseline (CPU, `yolov7.pt`, `--img-size 640 --conf-thres 0.25 --iou-thres 0.45 --no-trace --nosave`):**
   - `bus.jpg`: 4 persons, 1 bus, 1 tie (`658.6ms` infer, `14.8ms` NMS)
   - `horses.jpg`: 5 horses (`510.7ms` infer, `0.0ms` NMS)
   - `image1.jpg`: 2 persons, 1 tie, 1 cake (`616.5ms` infer, `0.0ms` NMS)
   - `image2.jpg`: 2 persons, 1 sports ball (`541.1ms` infer, `2.0ms` NMS)
   - `image3.jpg`: 1 dog, 1 horse (`521.0ms` infer, `0.0ms` NMS)
   - `zidane.jpg`: 3 persons, 1 tie (`450.8ms` infer, `2.1ms` NMS)
3. **Reusable inference module (`scripts/verify_milestone1.py`):**
   - `yolov7.pt` CPU (FP32): 6/6 public images detected matching classes (`536.0–699.1ms` infer)
   - `yolov7.pt` CUDA `cuda:0` (FP32): 6/6 public images detected (`60.9–67.8ms` infer)
   - `yolov7.pt` CUDA `cuda:0` (FP16): 6/6 public images detected (`72.4–81.8ms` infer)
   - `yolov7-tiny.pt` CPU (FP32): 6/6 public images (`81.2–116.8ms` infer; 5 dets `bus.jpg`, 5 `horses.jpg`, 4 `image1.jpg`, 3 `image2.jpg`, 2 `image3.jpg`, 3 `zidane.jpg`)
   - `yolov7-tiny.pt` CUDA `cuda:0` (FP32): `40.3–49.8ms` infer
   - `yolov7-tiny.pt` CUDA `cuda:0` (FP16): `48.8–55.5ms` infer
4. **Automated tests (`.\.venv\Scripts\python.exe -m pytest -v tests/test_inference_m1.py`):**
   - `14 passed` in `47.08s` (covering CPU FP32 for `yolov7.pt` & `yolov7-tiny.pt`, CUDA FP32 & FP16, `detect.py` parity on `bus.jpg`, blank image 0-detection handling, EXIF orientation, threshold/max-det filtering, CPU FP16 rejection, missing/incompatible checkpoints, and invalid images).

## 6. Acceptance Criteria

| Criterion | Status | Evidence |
| --- | :---: | --- |
| Official pretrained YOLOv7 checkpoint loads successfully | **PASS** | `yolov7.pt` and `yolov7-tiny.pt` loaded via upstream `attempt_load` (`80` classes) |
| Real model inference runs on public images | **PASS** | Executed on all 6 images in `third_party/yolov7/inference/images/` |
| Inference module returns actual detections | **PASS** | `YOLOv7Detector` returns `Detection` items matching upstream `detect.py` |
| Bounding boxes correspond to original image dimensions | **PASS** | Verified in `test_cpu_inference_on_public_images`, `test_exif_orientation_preserved`, and `test_cuda_inference_on_public_images` |
| CPU execution is verified | **PASS** | Verified in `verify_milestone1.py` and `pytest` |
| GPU execution is verified (RTX 3050 CUDA 12.1, FP32 & FP16) | **PASS** | Verified on `NVIDIA GeForce RTX 3050 Laptop GPU` (`fp16=False` and `fp16=True`) |
| Environment installation is reproducible | **PASS** | Pinned `requirements.txt`, `requirements-dev.txt`, `scripts/setup_yolov7.py`, `scripts/download_public_weights.py` |
| No model training performed | **PASS** | Inference-only (`eval()` + `torch.inference_mode()`) |
