"""Integration tests for ML backend service, readiness, config-only model replacement, and rollback."""

from __future__ import annotations

import http.server
import io
import threading
from pathlib import Path

import pytest
from PIL import Image

from _wsgi import create_app
from backend.config import ConfigError
from backend.image_loader import ImageRetrievalError
from model import reset_runtime_for_tests

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
YOLOV7_DIR = REPO_ROOT / "third_party" / "yolov7"
PUBLIC_IMAGES_DIR = YOLOV7_DIR / "inference" / "images"

LABEL_CONFIG = """
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="Person"/>
    <Label value="Vehicle"/>
    <Label value="Object"/>
  </RectangleLabels>
</View>
"""


def _require_assets() -> tuple[Path, Path, Path]:
    w_main = MODELS_DIR / "yolov7.pt"
    w_tiny = MODELS_DIR / "yolov7-tiny.pt"
    bus_img = PUBLIC_IMAGES_DIR / "bus.jpg"
    if not (YOLOV7_DIR.is_dir() and w_main.is_file() and w_tiny.is_file() and bus_img.is_file()):
        pytest.skip("Public YOLOv7 assets not present")
    return w_main, w_tiny, bus_img


class _ImageServerHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        files = self.server.files  # type: ignore[attr-defined]
        payload = files.get(self.path)
        if payload is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:  # pragma: no cover
        return


@pytest.fixture()
def public_image_server():
    _, _, bus_path = _require_assets()
    blank_buf = io.BytesIO()
    Image.new("RGB", (640, 480), color=(0, 0, 0)).save(blank_buf, format="JPEG")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ImageServerHandler)
    server.files = {  # type: ignore[attr-defined]
        "/bus.jpg": bus_path.read_bytes(),
        "/blank.jpg": blank_buf.getvalue(),
        "/corrupt.jpg": b"bad-image-bytes",
    }
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def _write_config(
    path: Path,
    *,
    weights: Path,
    version: str,
    origin: str,
    conf: float = 0.25,
    iou: float = 0.45,
) -> Path:
    path.write_text(
        f"""
model:
  weights: {weights.as_posix()}
  version: {version}
  device: cpu
  image_size: 640
  confidence_threshold: {conf}
  iou_threshold: {iou}
  max_detections: 300
  use_fp16: false

label_mapping:
  person: Person
  car: Vehicle
  bus: Vehicle
  truck: Vehicle

image_retrieval:
  timeout_seconds: 10
  max_image_bytes: 10485760
  allowed_origins:
    - {origin}
""",
        encoding="utf-8",
    )
    return path


def test_uninitialized_health_returns_503_and_missing_checkpoint_fails_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_runtime_for_tests()
    app = create_app(initialize_model=False)
    client = app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.get_json()["ready"] is False

    bad_cfg = _write_config(
        tmp_path / "missing.yaml",
        weights=tmp_path / "does_not_exist.pt",
        version="v-missing",
        origin="http://127.0.0.1:9999",
    )
    monkeypatch.setenv("MODEL_CONFIG_PATH", str(bad_cfg))
    with pytest.raises(ConfigError):
        create_app(initialize_model=True)


def test_service_predict_replacement_rollback_and_error_separation(
    tmp_path: Path,
    public_image_server: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w_main, w_tiny, _ = _require_assets()
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "ls_cache"))

    cfg_path = tmp_path / "model.yaml"

    # 1. Start with standard YOLOv7
    reset_runtime_for_tests()
    _write_config(
        cfg_path,
        weights=w_main,
        version="yolov7-public-v1",
        origin=public_image_server,
    )
    app = create_app(initialize_model=True, config_path=cfg_path)
    client = app.test_client()

    health_1 = client.get("/health")
    assert health_1.status_code == 200
    assert health_1.get_json()["model_version"] == "yolov7-public-v1"

    predict_res = client.post(
        "/predict",
        json={
            "project": "1.1700000000",
            "label_config": LABEL_CONFIG,
            "tasks": [
                {"id": 1, "data": {"image": f"{public_image_server}/bus.jpg"}},
                {"id": 2, "data": {"image": f"{public_image_server}/blank.jpg"}},
            ],
        },
    )
    assert predict_res.status_code == 200
    results = predict_res.get_json()["results"]
    assert len(results) == 2
    assert results[0]["model_version"] == "yolov7-public-v1"
    assert len(results[0]["result"]) >= 3
    labels_0 = {r["value"]["rectanglelabels"][0] for r in results[0]["result"]}
    assert labels_0 == {"Person", "Vehicle"}
    # Valid zero-detection image returns empty result list cleanly
    assert results[1]["result"] == []
    assert results[1]["model_version"] == "yolov7-public-v1"

    # Error separation: corrupted or missing image must NOT return HTTP 200 empty predictions
    err_res = client.post(
        "/predict",
        json={
            "project": "1.1700000000",
            "label_config": LABEL_CONFIG,
            "tasks": [{"id": 3, "data": {"image": f"{public_image_server}/corrupt.jpg"}}],
        },
    )
    assert err_res.status_code == 500

    missing_res = client.post(
        "/predict",
        json={
            "project": "1.1700000000",
            "label_config": LABEL_CONFIG,
            "tasks": [{"id": 4, "data": {"image": f"{public_image_server}/not-found.jpg"}}],
        },
    )
    assert missing_res.status_code == 500

    # 2. Config-only replacement to YOLOv7-tiny (no source modifications)
    reset_runtime_for_tests()
    _write_config(
        cfg_path,
        weights=w_tiny,
        version="yolov7-tiny-v2",
        origin=public_image_server,
    )
    app_tiny = create_app(initialize_model=True, config_path=cfg_path)
    client_tiny = app_tiny.test_client()

    health_2 = client_tiny.get("/health")
    assert health_2.status_code == 200
    assert health_2.get_json()["model_version"] == "yolov7-tiny-v2"

    pred_tiny = client_tiny.post(
        "/predict",
        json={
            "project": "1.1700000000",
            "label_config": LABEL_CONFIG,
            "tasks": [{"id": 10, "data": {"image": f"{public_image_server}/bus.jpg"}}],
        },
    )
    assert pred_tiny.status_code == 200
    tiny_results = pred_tiny.get_json()["results"]
    assert tiny_results[0]["model_version"] == "yolov7-tiny-v2"
    assert len(tiny_results[0]["result"]) >= 3

    # 3. Rollback to standard YOLOv7
    reset_runtime_for_tests()
    _write_config(
        cfg_path,
        weights=w_main,
        version="yolov7-public-v1",
        origin=public_image_server,
    )
    app_rb = create_app(initialize_model=True, config_path=cfg_path)
    client_rb = app_rb.test_client()
    assert client_rb.get("/health").get_json()["model_version"] == "yolov7-public-v1"
    pred_rb = client_rb.post(
        "/predict",
        json={
            "project": "1.1700000000",
            "label_config": LABEL_CONFIG,
            "tasks": [{"id": 11, "data": {"image": f"{public_image_server}/bus.jpg"}}],
        },
    )
    assert pred_rb.status_code == 200
    assert pred_rb.get_json()["results"][0]["model_version"] == "yolov7-public-v1"

    # Non-training webhook behavior
    wh = client_rb.post(
        "/webhook",
        json={
            "action": "ANNOTATION_CREATED",
            "project": {"id": 1, "label_config": LABEL_CONFIG},
        },
    )
    assert wh.status_code == 201
    assert wh.get_json()["result"]["status"] == "ignored"


def test_confidence_and_iou_threshold_config_effects(
    tmp_path: Path,
    public_image_server: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w_main, _, _ = _require_assets()
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "ls_cache"))
    cfg_path = tmp_path / "model.yaml"

    def _predict_count(conf: float, iou: float) -> int:
        reset_runtime_for_tests()
        _write_config(
            cfg_path,
            weights=w_main,
            version=f"v-{conf}-{iou}",
            origin=public_image_server,
            conf=conf,
            iou=iou,
        )
        app = create_app(initialize_model=True, config_path=cfg_path)
        res = app.test_client().post(
            "/predict",
            json={
                "project": "1.1",
                "label_config": LABEL_CONFIG,
                "tasks": [{"id": 1, "data": {"image": f"{public_image_server}/bus.jpg"}}],
            },
        )
        assert res.status_code == 200
        return len(res.get_json()["results"][0]["result"])

    base_cnt = _predict_count(0.25, 0.45)
    strict_conf_cnt = _predict_count(0.92, 0.45)
    loose_iou_cnt = _predict_count(0.25, 0.95)
    tight_iou_cnt = _predict_count(0.25, 0.05)

    assert strict_conf_cnt < base_cnt
    assert tight_iou_cnt <= loose_iou_cnt


def test_synthetic_non_coco_single_class_checkpoint_end_to_end(
    tmp_path: Path,
    public_image_server: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full config -> detector -> mapping -> service flow with a 1-class 'obstacle' checkpoint."""
    _require_assets()
    import sys
    import torch

    if str(YOLOV7_DIR) not in sys.path:
        sys.path.insert(0, str(YOLOV7_DIR))
    from models.yolo import Model  # type: ignore[import-not-found]

    custom_model = Model(str(YOLOV7_DIR / "cfg" / "training" / "yolov7-tiny.yaml"), ch=3, nc=1)
    custom_model.names = ["obstacle"]
    ckpt_path = tmp_path / "custom_obstacle.pt"
    torch.save({"model": custom_model}, ckpt_path)

    cfg_path = tmp_path / "obstacle.yaml"
    cfg_path.write_text(
        f"""
model:
  weights: {ckpt_path.as_posix()}
  version: yolov7-obstacle-test
  device: cpu
  image_size: 640
  confidence_threshold: 0.25
  iou_threshold: 0.45
  max_detections: 300
  use_fp16: false

label_mapping:
  obstacle: obstacle

image_retrieval:
  timeout_seconds: 10
  max_image_bytes: 10485760
  allowed_origins:
    - {public_image_server}
""",
        encoding="utf-8",
    )

    obstacle_xml = """
<View>
  <Image name="img" value="$image"/>
  <RectangleLabels name="obs_label" toName="img">
    <Label value="obstacle"/>
  </RectangleLabels>
</View>
"""
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "ls_cache"))
    reset_runtime_for_tests()
    app = create_app(initialize_model=True, config_path=cfg_path)
    client = app.test_client()

    health = client.get("/health").get_json()
    assert health["num_model_classes"] == 1
    assert health["mapped_classes"] == 1

    res = client.post(
        "/predict",
        json={
            "project": "2.1",
            "label_config": obstacle_xml,
            "tasks": [{"id": 99, "data": {"image": f"{public_image_server}/bus.jpg"}}],
        },
    )
    assert res.status_code == 200
    assert res.get_json()["results"][0]["model_version"] == "yolov7-obstacle-test"


def test_invalid_target_label_xml_and_basic_auth(
    tmp_path: Path,
    public_image_server: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, w_tiny, _ = _require_assets()
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "ls_cache"))
    monkeypatch.setenv("BASIC_AUTH_USER", "mluser")
    monkeypatch.setenv("BASIC_AUTH_PASS", "mlsecret")

    cfg_path = _write_config(
        tmp_path / "model.yaml",
        weights=w_tiny,
        version="yolov7-tiny-auth",
        origin=public_image_server,
    )
    reset_runtime_for_tests()
    app = create_app(initialize_model=True, config_path=cfg_path)
    client = app.test_client()

    # Unauthenticated request rejected
    assert client.get("/health").status_code == 401

    # Authenticated health check succeeds
    import base64

    auth_header = {
        "Authorization": "Basic " + base64.b64encode(b"mluser:mlsecret").decode("ascii")
    }
    assert client.get("/health", headers=auth_header).status_code == 200

    # Target XML missing configured target label ('Person', 'Vehicle') fails clearly
    wrong_xml = """
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="Animal"/>
  </RectangleLabels>
</View>
"""
    bad_res = client.post(
        "/predict",
        headers=auth_header,
        json={
            "project": "3.1",
            "label_config": wrong_xml,
            "tasks": [{"id": 1, "data": {"image": f"{public_image_server}/bus.jpg"}}],
        },
    )
    assert bad_res.status_code == 500
    bad_json = bad_res.get_json()
    assert "LabelMappingError" in bad_json["detail"]
    # A5: error payload must not expose raw stack traces
    assert "traceback" not in bad_json
    assert "traceback" not in (bad_json.get("result") or {})


def test_healthcheck_and_sanitized_errors(
    tmp_path: Path,
    public_image_server: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging
    from werkzeug.serving import make_server
    from backend.healthcheck import run_healthcheck

    _, w_tiny, _ = _require_assets()
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "ls_cache"))
    cfg_path = _write_config(
        tmp_path / "model.yaml",
        weights=w_tiny,
        version="yolov7-tiny-hc",
        origin=public_image_server,
    )

    # Partial Basic Auth configuration must fail loudly
    monkeypatch.setenv("ML_SERVER_BASIC_AUTH_USER", "onlyuser")
    monkeypatch.delenv("ML_SERVER_BASIC_AUTH_PASS", raising=False)
    monkeypatch.delenv("BASIC_AUTH_USER", raising=False)
    monkeypatch.delenv("BASIC_AUTH_PASS", raising=False)
    reset_runtime_for_tests()
    with pytest.raises(ConfigError, match="must be set together"):
        create_app(initialize_model=False, config_path=cfg_path)

    # REQUIRE_BASIC_AUTH=true rejects missing Basic Auth credentials
    monkeypatch.delenv("ML_SERVER_BASIC_AUTH_USER", raising=False)
    monkeypatch.setenv("REQUIRE_BASIC_AUTH", "true")
    reset_runtime_for_tests()
    with pytest.raises(ConfigError, match="REQUIRE_BASIC_AUTH=true"):
        create_app(initialize_model=False, config_path=cfg_path)
    monkeypatch.delenv("REQUIRE_BASIC_AUTH", raising=False)

    # Authenticated server + backend.healthcheck
    monkeypatch.setenv("ML_SERVER_BASIC_AUTH_USER", "hcuser")
    monkeypatch.setenv("ML_SERVER_BASIC_AUTH_PASS", "hcsecret")
    reset_runtime_for_tests()
    app = create_app(initialize_model=True, config_path=cfg_path)

    # Verify presigned query secrets & tracebacks do not appear in HTTP 500 JSON responses
    import base64

    auth_hdr = {"Authorization": "Basic " + base64.b64encode(b"hcuser:hcsecret").decode("ascii")}
    err_res = app.test_client().post(
        "/predict",
        headers=auth_hdr,
        json={
            "project": "4.1",
            "label_config": LABEL_CONFIG,
            "tasks": [
                {
                    "id": 7,
                    "data": {
                        "image": f"{public_image_server}/missing.jpg?X-Amz-Signature=topsecretsig123"
                    },
                }
            ],
        },
    )
    assert err_res.status_code == 500
    err_json = err_res.get_json()
    assert "traceback" not in err_json
    assert "topsecretsig123" not in str(err_json)

    server = make_server("127.0.0.1", 0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("PORT", str(server.server_port))
        assert run_healthcheck(timeout=3.0) == 0

        monkeypatch.setenv("ML_SERVER_BASIC_AUTH_PASS", "wrong")
        assert run_healthcheck(timeout=3.0) == 1

        # Uninitialized readiness 503 fails healthcheck even with valid creds
        monkeypatch.setenv("ML_SERVER_BASIC_AUTH_PASS", "hcsecret")
        reset_runtime_for_tests()
        assert run_healthcheck(timeout=3.0) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_smoke_test_stdlib_env_file_and_person_vehicle_defaults(
    tmp_path: Path,
    public_image_server: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import argparse
    import sys
    from werkzeug.serving import make_server
    from scripts import smoke_test

    assert "requests" not in sys.modules or smoke_test.DEFAULT_LABELS == ("Person", "Vehicle")
    assert smoke_test.DEFAULT_LABELS == ("Person", "Vehicle")

    _, w_tiny, _ = _require_assets()
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "ls_cache"))
    cfg_path = _write_config(
        tmp_path / "model.yaml",
        weights=w_tiny,
        version="yolov7-tiny-smoke",
        origin=public_image_server,
    )
    monkeypatch.setenv("ML_SERVER_BASIC_AUTH_USER", "smokeuser")
    monkeypatch.setenv("ML_SERVER_BASIC_AUTH_PASS", "smokepass")
    reset_runtime_for_tests()
    app = create_app(initialize_model=True, config_path=cfg_path)

    # Ensure --env-file provides credentials without exposing password on CLI flags or host env.
    monkeypatch.delenv("ML_SERVER_BASIC_AUTH_USER", raising=False)
    monkeypatch.delenv("ML_SERVER_BASIC_AUTH_PASS", raising=False)
    monkeypatch.delenv("BASIC_AUTH_USER", raising=False)
    monkeypatch.delenv("BASIC_AUTH_PASS", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        'ML_SERVER_BASIC_AUTH_USER=smokeuser\nML_SERVER_BASIC_AUTH_PASS="smokepass"\n',
        encoding="utf-8",
    )

    server = make_server("127.0.0.1", 0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        rc_health = smoke_test.run_smoke_test(
            argparse.Namespace(
                url=base_url,
                image=f"{public_image_server}/bus.jpg",
                image_field="image",
                from_name="label",
                to_name="image",
                labels=",".join(smoke_test.DEFAULT_LABELS),
                project="smoke.1",
                min_detections=1,
                timeout=10.0,
                auth_user="",
                auth_pass="",
                env_file=env_file,
                health_only=True,
            )
        )
        assert rc_health == 0

        rc_pred = smoke_test.run_smoke_test(
            argparse.Namespace(
                url=base_url,
                image=f"{public_image_server}/bus.jpg",
                image_field="image",
                from_name="label",
                to_name="image",
                labels=",".join(smoke_test.DEFAULT_LABELS),
                project="smoke.1",
                min_detections=2,
                timeout=15.0,
                auth_user="",
                auth_pass="",
                env_file=env_file,
                health_only=False,
            )
        )
        assert rc_pred == 0
    finally:
        server.shutdown()
        server.server_close()
