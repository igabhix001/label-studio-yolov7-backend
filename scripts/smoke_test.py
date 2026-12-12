"""End-to-end HTTP smoke test against a running YOLOv7 Label Studio ML backend."""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

DEFAULT_PUBLIC_IMAGE = (
    "https://raw.githubusercontent.com/WongKinYiu/yolov7/main/inference/images/bus.jpg"
)
DEFAULT_LABELS = ("Person", "Vehicle")


def _build_label_config(
    from_name: str,
    to_name: str,
    image_field: str,
    labels: list[str],
) -> str:
    label_nodes = "\n".join(f'    <Label value="{name}"/>' for name in labels)
    return (
        "<View>\n"
        f'  <Image name="{to_name}" value="${image_field}"/>\n'
        f'  <RectangleLabels name="{from_name}" toName="{to_name}">\n'
        f"{label_nodes}\n"
        "  </RectangleLabels>\n"
        "</View>"
    )


def _strip_query_fragment(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme and parts.netloc:
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    return parts.path


def _load_env_file(env_path: Path | None) -> dict[str, str]:
    """Read key=value entries from a dotenv file without executing shell code."""
    if env_path is None:
        return {}
    if not env_path.is_file():
        raise FileNotFoundError(f"Env file not found: {env_path}")
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        values[key] = val
    return values


def _resolve_basic_auth(args: argparse.Namespace) -> tuple[str, str] | None:
    env_file_vars = _load_env_file(getattr(args, "env_file", None))
    user = (
        args.auth_user
        or os.environ.get("ML_SERVER_BASIC_AUTH_USER")
        or os.environ.get("BASIC_AUTH_USER")
        or env_file_vars.get("ML_SERVER_BASIC_AUTH_USER")
        or env_file_vars.get("BASIC_AUTH_USER")
    )
    pw = (
        args.auth_pass
        or os.environ.get("ML_SERVER_BASIC_AUTH_PASS")
        or os.environ.get("BASIC_AUTH_PASS")
        or env_file_vars.get("ML_SERVER_BASIC_AUTH_PASS")
        or env_file_vars.get("BASIC_AUTH_PASS")
    )
    if bool(user) != bool(pw):
        raise ValueError("Both Basic Auth username and password are required when one is provided.")
    return (user, pw) if user and pw else None


def _http_json(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    auth: tuple[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, str, Any]:
    """Perform a standard-library HTTP request and parse JSON when HTTP 200."""
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if body_bytes is not None:
        headers["Content-Type"] = "application/json"
    if auth is not None:
        raw_creds = f"{auth[0]}:{auth[1]}".encode("utf-8")
        encoded = base64.b64encode(raw_creds).decode("ascii")
        headers["Authorization"] = f"Basic {encoded}"

    req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(text) if text else {}
            return int(resp.status), text, parsed
    except urllib.error.HTTPError as err:
        err_text = err.read().decode("utf-8", errors="replace")
        return int(err.code), err_text, None


def _validate_results(
    results: list[dict[str, Any]],
    *,
    expected_from_name: str,
    expected_to_name: str,
    min_detections: int,
) -> tuple[str | None, list[dict[str, Any]]]:
    if len(results) != 1:
        raise ValueError(f"Expected 1 task prediction entry, got {len(results)}.")
    entry = results[0]
    regions = entry.get("result")
    if not isinstance(regions, list):
        raise ValueError("Prediction entry missing 'result' list.")
    if len(regions) < min_detections:
        raise ValueError(f"Expected at least {min_detections} detection(s), got {len(regions)}.")

    for region in regions:
        if region.get("from_name") != expected_from_name or region.get("to_name") != expected_to_name:
            raise ValueError(
                f"Region control names mismatch: {region.get('from_name')!r}/{region.get('to_name')!r}"
            )
        if region.get("type") != "rectanglelabels":
            raise ValueError(f"Unexpected region type: {region.get('type')!r}")
        value = region.get("value") or {}
        for key in ("x", "y", "width", "height"):
            num = float(value[key])
            if not math.isfinite(num) or num < 0.0 or num > 100.0:
                raise ValueError(f"Invalid percentage value {key}={num!r}")
        if float(value["width"]) <= 0.0 or float(value["height"]) <= 0.0:
            raise ValueError("Region width and height must be positive.")
        if not value.get("rectanglelabels"):
            raise ValueError("Region missing non-empty rectanglelabels list.")

    return entry.get("model_version"), regions


def run_smoke_test(args: argparse.Namespace) -> int:
    base_url = args.url.rstrip("/")
    auth = _resolve_basic_auth(args)

    status_code, raw_text, health_payload = _http_json(
        "GET", f"{base_url}/health", auth=auth, timeout=args.timeout
    )
    if status_code != 200:
        raise RuntimeError(f"/health returned HTTP {status_code}: {raw_text}")
    if not isinstance(health_payload, dict) or health_payload.get("ready") is not True:
        raise RuntimeError(f"Backend not ready: {health_payload}")
    print(
        f"[HEALTH PASS] status={health_payload.get('status')} ready={health_payload.get('ready')} "
        f"model_version={health_payload.get('model_version')} device={health_payload.get('device')} "
        f"fp16={health_payload.get('fp16')} mapped_classes={health_payload.get('mapped_classes')}"
    )
    if getattr(args, "health_only", False):
        return 0

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    label_config = _build_label_config(args.from_name, args.to_name, args.image_field, labels)
    payload = {
        "project": args.project,
        "label_config": label_config,
        "tasks": [{"id": 1, "data": {args.image_field: args.image}}],
    }
    pred_status, pred_text, body = _http_json(
        "POST",
        f"{base_url}/predict",
        payload=payload,
        auth=auth,
        timeout=args.timeout,
    )
    if pred_status != 200 or not isinstance(body, dict):
        raise RuntimeError(f"/predict returned HTTP {pred_status}: {pred_text}")
    model_version, regions = _validate_results(
        body.get("results", []),
        expected_from_name=args.from_name,
        expected_to_name=args.to_name,
        min_detections=args.min_detections,
    )
    summary = ", ".join(
        f"{r['value']['rectanglelabels'][0]}({r['score']:.2f})" for r in regions[:5]
    )
    extra = f" (+{len(regions) - 5} more)" if len(regions) > 5 else ""
    print(
        f"[PREDICT PASS] image='{_strip_query_fragment(args.image)}' "
        f"model_version={model_version} regions={len(regions)} | {summary}{extra}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a running YOLOv7 Label Studio ML backend.")
    parser.add_argument("--url", default="http://127.0.0.1:9090", help="Backend base URL.")
    parser.add_argument("--image", default=DEFAULT_PUBLIC_IMAGE, help="Public image URL or LS path.")
    parser.add_argument("--image-field", default="image", help="Task data field name.")
    parser.add_argument("--from-name", default="label", help="RectangleLabels tag name.")
    parser.add_argument("--to-name", default="image", help="Image tag name.")
    parser.add_argument("--labels", default=",".join(DEFAULT_LABELS), help="Comma-separated LS labels.")
    parser.add_argument("--project", default="smoke.1", help="Synthetic project identifier.")
    parser.add_argument("--min-detections", type=int, default=1, help="Minimum expected regions.")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP request timeout seconds.")
    parser.add_argument("--auth-user", default="", help="Optional Basic Auth username (prefer env or --env-file).")
    parser.add_argument("--auth-pass", default="", help="Optional Basic Auth password (prefer env or --env-file).")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env file path to read Basic Auth creds without CLI args.")
    parser.add_argument("--health-only", action="store_true", help="Verify /health readiness only and skip /predict.")
    args = parser.parse_args()
    try:
        return run_smoke_test(args)
    except Exception as exc:
        print(f"[SMOKE TEST FAIL] {exc.__class__.__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
