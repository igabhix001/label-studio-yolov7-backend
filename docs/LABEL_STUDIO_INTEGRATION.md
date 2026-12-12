# Label Studio 1.23.0 Integration & Annotation Workflow

This guide documents the verified workflow between **Label Studio `1.23.0` (`Community`)** and the YOLOv7 ML backend.

---

## 1. Compatible Labeling Configuration (XML)

The backend supports standard Label Studio object-detection configurations containing one `<Image>` object tag and one `<RectangleLabels>` control tag. Tag names and image data fields are resolved **dynamically** from the project's XML—do not worry if your project uses names other than `image` or `label`.

### Custom Single-Class Obstacle Example (`obstacle`)

```xml
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="obstacle" background="#FFA39E"/>
  </RectangleLabels>
</View>
```

### Multi-Class / Custom Control Names Example

```xml
<View>
  <Image name="frame_view" value="$photo_url"/>
  <RectangleLabels name="det_boxes" toName="frame_view">
    <Label value="Person" background="#FFA39E"/>
    <Label value="Vehicle" background="#D3F261"/>
    <Label value="Object" background="#87E8DE"/>
    <Label value="obstacle" background="#FFD666"/>
  </RectangleLabels>
</View>
```

Requirement: Every target label value listed in `configs/model.yaml` under `label_mapping` must exist as a `<Label value="..."/>` in the Label Studio project's XML configuration (case-sensitive). Otherwise `/predict` returns an explicit `LabelMappingError`.

---

## 2. Connecting the Backend in Label Studio UI

1. Open your project → **Settings → Model → Connect Model**.
2. Fill in:
   - **Name:** e.g. `YOLOv7 Object Detector`
   - **Backend URL:** The **HTTPS endpoint** reachable from the Label Studio server (e.g., `https://yolo-ml.internal.example.com`; for local Docker dev Compose stacks, use the Compose DNS name `http://yolov7-backend:9090`, never `localhost`).
   - **Authentication Method:** Choose **Basic Authentication** and enter your `ML_SERVER_BASIC_AUTH_USER` / `ML_SERVER_BASIC_AUTH_PASS`.
   - **Interactive preannotations:** Leave off unless explicitly desired during manual canvas interaction (batch pre-labeling via Data Manager is recommended).
3. Click **Validate and Save**.
4. Confirm the model card shows **`Connected`**.
5. **Verify Training Trigger Stays Disabled:** Confirm **"Start model training on annotation submission"** remains **unchecked (OFF)**. (Even if toggled accidentally, `YOLOv7MLBackend.fit()` ignores training webhook events safely without running training.)

![Connected ML backend card](./assets/m3/01_ml_backend_connected.png)

---

## 3. Retrieving Predictions Natively

1. Open **Data Manager** inside the project.
2. Select one or more tasks (start with a small batch of 2–5 tasks to confirm coordinate alignment and label mapping).
3. Open **Actions → Retrieve Predictions** and click **Confirm**.
4. Label Studio calls `/predict`, receives percentage coordinates (`0–100%`) scaled against original image dimensions, and stores each result as a **Prediction** tagged with your configured `model.version` (for example, `yolov7-public-v1` or `obstacle-v1`).

![Public portrait detections in Label Studio](./assets/m3/02_predictions_portrait_bus.png)

*(If tasks already contain predictions matching the current `model_version`, Label Studio skips them. Increment `model.version` when swapping weights or thresholds—see [`docs/MODEL_REPLACEMENT.md`](./MODEL_REPLACEMENT.md).)*

---

## 4. Reviewing, Editing & Submitting Human Annotations

Predictions from YOLOv7 are **suggestions only**. Annotators always review, correct, and submit final annotations manually:

1. Open a task in the Label Studio labeling editor.
   - If multiple model versions have predictions on the same task (e.g., after a checkpoint update), switch between prediction tabs (`yolov7-public-v1`, `yolov7-tiny-v2`, `obstacle-v1`) or compare versions under **Settings → Predictions**.
2. **Edit predicted bounding boxes:** Drag edges/corners or edit X/Y/W/H in the right-hand **Info** panel (for example, resizing vertical obstacles to stop below the horizon line per your labeling guidelines).
3. **Delete false positives / duplicates:** Select unwanted boxes in the **Regions** list and press `Backspace`/`Delete` or click the trash icon.
4. **Add missed objects:** Select the desired `<Label>` (or press hotkey `1`), draw the rectangle directly on the canvas.
5. **Reassign labels:** When using multi-class XML, select a box and click the corrected label pill.
6. Click **Submit** to save the reviewed **Annotation**.

| Before Correction (Raw Model Pre-Labels) | After Human Review & Submission |
|---|---|
| ![Raw lawn obstacle suggestions](./assets/m3/10_obstacle_lawn_prelabel.png) | ![Reviewed and submitted annotation](./assets/m3/11_obstacle_lawn_corrected.png) |

---

## 5. Predictions vs. Completed Annotations

- **Strict Separation:** Label Studio stores model outputs (`Predictions`) separately from human-submitted results (`Annotations`, linked via `parent_prediction` when initialized from a suggestion).
- **Non-Destructive Guarantee:** Running **Retrieve Predictions** or changing ML model versions never overwrites, modifies, or deletes existing human-submitted annotations.
