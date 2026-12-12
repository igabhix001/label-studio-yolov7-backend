"""Container healthcheck script supporting unauthenticated and Basic-Auth backends."""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.request


def run_healthcheck(*, timeout: float = 5.0) -> int:
    """Query local /health using container env Basic Auth if configured.

    Reads credentials strictly in-process from environment variables and never
    prints credentials, headers, or detailed response bodies.
    """
    port = os.environ.get("PORT", "9090").strip() or "9090"
    user = os.environ.get("BASIC_AUTH_USER") or os.environ.get("ML_SERVER_BASIC_AUTH_USER") or ""
    password = os.environ.get("BASIC_AUTH_PASS") or os.environ.get("ML_SERVER_BASIC_AUTH_PASS") or ""

    if bool(user) != bool(password):
        return 1

    url = f"http://127.0.0.1:{port}/health"
    req = urllib.request.Request(url, method="GET")
    if user and password:
        raw_creds = f"{user}:{password}".encode("utf-8")
        encoded = base64.b64encode(raw_creds).decode("ascii")
        req.add_header("Authorization", f"Basic {encoded}")

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return 1
            payload = json.loads(resp.read().decode("utf-8"))
            return 0 if isinstance(payload, dict) and payload.get("ready") is True else 1
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return 1


if __name__ == "__main__":
    sys.exit(run_healthcheck())
