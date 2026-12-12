# Third-Party Notices & Licensing

This project integrates open-source upstream software and public test media at pinned revisions. All upstream copyright notices, license texts, patches, and attribution records are preserved below and in [`licenses/`](./licenses/).

---

## 1. WongKinYiu/yolov7

- **Source:** https://github.com/WongKinYiu/yolov7
- **Pinned Commit:** `a207844b1ce82d204ab36d87d496728d3d2348e7`
- **License:** GNU General Public License v3.0 (`GPL-3.0`)
- **Full License Text:** [`licenses/GPL-3.0-YOLOv7.md`](./licenses/GPL-3.0-YOLOv7.md) (also preserved in `third_party/yolov7/LICENSE.md` locally and `/opt/yolov7/LICENSE.md` in Docker containers)
- **Modifications / Reproducible Patch ([`patches/yolov7_torch26_weights_only.patch`](./patches/yolov7_torch26_weights_only.patch)):**
  - Updates `models/experimental.py:attempt_load()` to pass `weights_only=False` explicitly when loading operator-approved local YOLOv7 checkpoints under PyTorch `>=2.6` without disabling PyTorch deserialization protections globally.
- **GPL-3.0 Redistribution Notice:**
  - `label-studio-yolov7-backend` imports and runs GPL-3.0 `WongKinYiu/yolov7` modules within the same Python process (`backend/inference.py`). Under the GPL-3.0 copyleft provisions, any distribution or conveyance of combined source code or container images (outside strictly internal single-entity execution) requires preserving GPL-3.0 licensing, source availability for the corresponding complete source code (including patches and build scripts), and copyright notices.
- **Top-Level Repository License Status (Escalated):**
  - No top-level `LICENSE` file has been selected for `label-studio-yolov7-backend` without explicit authorization from the client. Client/legal confirmation is required to select an authorized top-level license (GPL-3.0-compatible if distributing combined software/images).

---

## 2. HumanSignal/label-studio-ml-backend

- **Source:** https://github.com/HumanSignal/label-studio-ml-backend
- **Pinned Commit:** `465409e4dab333ca8976da109120b901ea64b3b5`
- **License:** Apache License, Version 2.0 (note: upstream `LICENSE` in the repository root is Apache License 2.0; upstream `setup.py` trove metadata still lists an older MIT classifier)
- **Full License Text:** [`licenses/APACHE-2.0-label-studio-ml-backend.txt`](./licenses/APACHE-2.0-label-studio-ml-backend.txt)
- **Modifications / Reproducible Patch ([`patches/label_studio_ml_semver.patch`](./patches/label_studio_ml_semver.patch)):**
  - Widens `semver~=3.0.2` to `semver>=3.1.3,<4.0` in upstream `requirements.txt` during build/install via [`scripts/setup_label_studio_ml.py`](./scripts/setup_label_studio_ml.py), addressing `CVE-2026-140095` in `semver<3.1.3` without bypassing dependency verification.

---

## 3. Additional Core Runtime Libraries

- **`label-studio-sdk` (`2.1.6`):** Apache License 2.0
- **`torch` / `torchvision`:** BSD-style PyTorch license
- **`numpy`, `opencv-python-headless`, `Flask`, `PyYAML`, `requests`, `gunicorn`, `pillow`, `semver`:** Standard OSI-approved licenses (BSD / MIT / Apache-2.0 / HPND)

---

## 4. Public Demonstration Media & Screenshot Attributions

No raw Wikimedia Commons image files are redistributed in Git; however, documentation screenshots in `docs/assets/m3/` display public sample images inside the Label Studio 1.23.0 interface. Their sources and licenses are recorded below:

### Official YOLOv7 Sample Images (`WongKinYiu/yolov7/inference/images/`)
- `bus.jpg`, `zidane.jpg`, `horses.jpg` — bundled with the pinned `WongKinYiu/yolov7` repository (`a207844b1ce82d204ab36d87d496728d3d2348e7`, GPL-3.0 repository notice; COCO public sample imagery). Visible in `docs/assets/m3/02..08.png` and `12_gpu_backend_predictions.png`.

### Wikimedia Commons Outdoor Obstacle Sample Images (Visible in `docs/assets/m3/09..11.png`)
1. `bench_lawn.jpg` (`09_obstacle_bench_prelabel.png`):
   - **Title:** `File:City of London Cemetery Traditional Crematorium East Chapel from Memorial Gardens 6.jpg`
   - **Author:** Acabashi (`https://commons.wikimedia.org/wiki/User:Acabashi`)
   - **Source:** https://commons.wikimedia.org/wiki/File:City_of_London_Cemetery_Traditional_Crematorium_East_Chapel_from_Memorial_Gardens_6.jpg
   - **License:** `CC BY-SA 4.0` (`https://creativecommons.org/licenses/by-sa/4.0`)
2. `person_lawn.jpg` (`10_obstacle_lawn_prelabel.png`, `11_obstacle_lawn_corrected.png`):
   - **Title:** `File:-mypubliclandsroadtrip 2016- Something Different, Idaho Boater Parks (29432299216).jpg`
   - **Author:** `mypubliclands` (U.S. Bureau of Land Management)
   - **Source:** https://commons.wikimedia.org/wiki/File:-mypubliclandsroadtrip_2016-_Something_Different,_Idaho_Boater_Parks_(29432299216).jpg
   - **License:** `Public domain`
3. `walking_on_grass.jpg` (thumbnail strip in `09..11.png`):
   - **Title:** `File:(20260426 163816346 HDR) Berlin Sunday afternoon.jpg`
   - **Author:** Roy Zuo (`https://commons.wikimedia.org/wiki/User:RoyZuoMedia`)
   - **Source:** https://commons.wikimedia.org/wiki/File:(20260426_163816346_HDR)_Berlin_Sunday_afternoon.jpg
   - **License:** `CC BY-SA 4.0` (`https://creativecommons.org/licenses/by-sa/4.0`)
4. `open_lawn.jpg` (thumbnail strip in `09..11.png`):
   - **Title:** `File:Lawn and trees at Minnehaha Park, Spokane, Washington.jpg`
   - **Author:** Dannooll (`https://en.wikipedia.org/wiki/User:Dannooll`)
   - **Source:** https://commons.wikimedia.org/wiki/File:Lawn_and_trees_at_Minnehaha_Park,_Spokane,_Washington.jpg
   - **License:** `CC BY-SA 3.0` (`https://creativecommons.org/licenses/by-sa/3.0`)
5. `soccer_ball_grass.jpg` (thumbnail strip in `09..11.png`):
   - **Title:** `File:Soccer ball on grass.jpg`
   - **Author:** Speedrunz (`https://commons.wikimedia.org/wiki/User:Speedrunz`)
   - **Source:** https://commons.wikimedia.org/wiki/File:Soccer_ball_on_grass.jpg
   - **License:** `CC BY 4.0` (`https://creativecommons.org/licenses/by/4.0`)
6. `clean_meadow.jpg` (thumbnail strip in `09..11.png`):
   - **Title:** `File:Green Grass Lawn in the Park Enydriou Square Rhodes 8 August 2025.jpg`
   - **Author:** Pjotr Mahhonin
   - **Source:** https://commons.wikimedia.org/wiki/File:Green_Grass_Lawn_in_the_Park_Enydriou_Square_Rhodes_8_August_2025.jpg
   - **License:** `CC BY-SA 4.0` (`https://creativecommons.org/licenses/by-sa/4.0`)
7. `clean_turf_negative_synthetic.jpg` (thumbnail strip in `09..11.png`):
   - Synthetically generated solid-gradient test frame (`960x540`); zero external third-party copyright restrictions.

Because `docs/assets/m3/09_obstacle_bench_prelabel.png`, `10_obstacle_lawn_prelabel.png`, and `11_obstacle_lawn_corrected.png` include UI thumbnails or cropped views of `CC BY-SA 3.0`/`4.0` photographs, those three screenshots remain subject to `CC BY-SA 4.0` attribution and ShareAlike terms upon redistribution.
