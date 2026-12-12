"""End-to-end HTTP smoke test against a running YOLOv7 Label Studio ML backend."""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

DEFAULT_PUBLIC_IMAGE = (
    "https://raw.githubusercontent.com/WongKinYiu/yolov7/main/inference/images/bus.jpg"
)
DEFAULT_LABELS = ("Person", "Vehicle", "Object", "obstacle")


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


def _resolve_basic_auth(args: argparse.Namespace) -> tuple[str, str] | None:
    user = args.auth_user or os.environ.get("ML_SERVER_BASIC_AUTH_USER") or os.environ.get("BASIC_AUTH_USER")
    pw = args.auth_pass or os.environ.get("ML_SERVER_BASIC_AUTH_PASS") or os.environ.get("BASIC_AUTH_PASS")
    if bool(user) != bool(pw):
        raise ValueError("Both Basic Auth username and password are required when one is provided.")
    return (user, pw) if user and pw else None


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

    health_resp = requests.get(f"{base_url}/health", auth=auth, timeout=args.timeout)
    if health_resp.status_code != 200:
        raise RuntimeError(f"/health returned HTTP {health_resp.status_code}: {health_resp.text}")
    health_payload = health_resp.json()
    if health_payload.get("ready") is not True:
        raise RuntimeError(f"Backend not ready: {health_payload}")
    print(
        f"[HEALTH PASS] status={health_payload.get('status')} ready={health_payload.get('ready')} "
        f"model_version={health_payload.get('model_version')} device={health_payload.get('device')} "
        f"fp16={health_payload.get('fp16')} mapped_classes={health_payload.get('mapped_classes')}"
    )

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    label_config = _build_label_config(args.from_name, args.to_name, args.image_field, labels)
    payload = {
        "project": args.project,
        "label_config": label_config,
        "tasks": [{"id": 1, "data": {args.image_field: args.image}}],
    }
    pred_resp = requests.post(
        f"{base_url}/predict",
        json=payload,
        auth=auth,
        timeout=args.timeout,
    )
    if pred_resp.status_code != 200:
        raise RuntimeError(f"/predict returned HTTP {pred_resp.status_code}: {pred_resp.text}")
    body = pred_resp.json()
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
    parser.add_argument("--auth-user", default="", help="Optional Basic Auth username (or env).")
    parser.add_argument("--auth-pass", default="", help="Optional Basic Auth password (or env).")
    args = parser.parse_args()
    try:
        return run_smoke_test(args)
    except Exception as exc:
        print(f"[SMOKE TEST FAIL] {exc.__class__.__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
