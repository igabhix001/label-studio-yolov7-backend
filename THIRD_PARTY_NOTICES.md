# Third-Party Notices

This project integrates the following open-source upstream projects at pinned revisions.
All upstream license notices, copyrights, and obligations remain intact.

## 1. WongKinYiu/yolov7

- **Source:** https://github.com/WongKinYiu/yolov7
- **Pinned Commit:** `a207844b1ce82d204ab36d87d496728d3d2348e7`
- **License:** GNU General Public License v3.0 (GPL-3.0)
- **Upstream License File:** `third_party/yolov7/LICENSE.md` (or `/opt/yolov7/LICENSE.md` in Docker)
- **Local Reproducible Patch (`patches/yolov7_torch26_weights_only.patch`):**
  - Updates `models/experimental.py:attempt_load()` to pass `weights_only=False` explicitly when loading trusted local YOLOv7 checkpoints under PyTorch `>=2.6` (without globally disabling PyTorch deserialization protections).
- **Notes:**
  - The official YOLOv7 model architecture, preprocessing (`letterbox`), NMS (`non_max_suppression`), and coordinate scaling (`scale_coords`) utilities are loaded directly from the pinned upstream checkout.
  - Because `label-studio-yolov7-backend` imports and runs GPL-3.0 YOLOv7 code within the same Python process, any distribution/conveyance of combined binaries or container images must comply with GPL-3.0 source-availability obligations.

## 2. HumanSignal/label-studio-ml-backend

- **Source:** https://github.com/HumanSignal/label-studio-ml-backend
- **Pinned Commit:** `465409e4dab333ca8976da109120b901ea64b3b5`
- **License:** Apache License, Version 2.0
- **Notes:**
  - Used via the official `label-studio-ml` package for the Label Studio ML backend server and `LabelStudioMLBase` adapter interface.
