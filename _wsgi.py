"""WSGI entrypoint for the Label Studio YOLOv7 ML backend."""

from __future__ import annotations

import argparse
import logging
import logging.config
import os

from flask import jsonify
from label_studio_ml.api import init_app

from backend.image_loader import SensitiveDataFilter, install_log_redaction
from model import YOLOv7MLBackend, get_readiness_status, initialize_runtime


def _configure_logging(level_name: str | None = None) -> None:
    level = (level_name or os.getenv("LOG_LEVEL", "INFO")).upper()
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {
                    "format": "[%(asctime)s] [%(levelname)s] [%(name)s::%(funcName)s::%(lineno)d] %(message)s"
                }
            },
            "filters": {
                "sensitive_redact": {
                    "()": SensitiveDataFilter,
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "level": level,
                    "stream": "ext://sys.stdout",
                    "formatter": "standard",
                    "filters": ["sensitive_redact"],
                }
            },
            "root": {
                "level": level,
                "handlers": ["console"],
            },
        }
    )
    install_log_redaction()


def create_app(*, initialize_model: bool = True, config_path: str | None = None):
    """Initialize Flask WSGI app with readiness-aware /health endpoint."""
    _configure_logging()
    if initialize_model:
        initialize_runtime(config_path)

    basic_user = os.getenv("BASIC_AUTH_USER") or os.getenv("ML_SERVER_BASIC_AUTH_USER")
    basic_pass = os.getenv("BASIC_AUTH_PASS") or os.getenv("ML_SERVER_BASIC_AUTH_PASS")
    flask_app = init_app(
        model_class=YOLOv7MLBackend,
        basic_auth_user=basic_user,
        basic_auth_pass=basic_pass,
    )

    def _readiness_health():
        ready, payload = get_readiness_status()
        return jsonify(payload), (200 if ready else 503)

    # Override upstream blind 'UP' health handlers so readiness reflects model load state.
    flask_app.view_functions["health"] = _readiness_health
    if "health_alias" in flask_app.view_functions:
        flask_app.view_functions["health_alias"] = _readiness_health
    return flask_app


_cached_app = None


def __getattr__(name: str):
    """Lazily construct WSGI ``app`` for gunicorn (``_wsgi:app``) without import side effects."""
    global _cached_app
    if name == "app":
        if _cached_app is None:
            _cached_app = create_app(initialize_model=True)
        return _cached_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Label Studio YOLOv7 ML Backend")
    parser.add_argument("-p", "--port", type=int, default=int(os.getenv("PORT", "9090")))
    parser.add_argument("--host", type=str, default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--config", type=str, default=None, help="Path to YAML model config")
    parser.add_argument("--check", action="store_true", help="Validate config and load model, then exit")
    args = parser.parse_args()

    application = create_app(initialize_model=True, config_path=args.config)
    if args.check:
        ready, payload = get_readiness_status()
        print(payload)
        raise SystemExit(0 if ready else 1)
    application.run(host=args.host, port=args.port, debug=False)
