"""WSGI entrypoint for the Label Studio YOLOv7 ML backend."""

from __future__ import annotations

import argparse
import functools
import logging
import logging.config
import os

import label_studio_ml.api as ml_api
from flask import jsonify
from label_studio_ml.api import init_app
from label_studio_ml.exceptions import AnswerException

from backend.config import ConfigError
from backend.image_loader import (
    SensitiveDataFilter,
    install_log_redaction,
    redact_sensitive_text,
)
from model import YOLOv7MLBackend, get_readiness_status, initialize_runtime

logger = logging.getLogger(__name__)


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


def _unwrap_exception_handler(view_fn, endpoint_name: str):
    """Extract the inner route handler wrapped by upstream ``exception_handler``."""
    closure = getattr(view_fn, "__closure__", None) or ()
    for cell in closure:
        candidate = cell.cell_contents
        if (
            callable(candidate)
            and candidate is not view_fn
            and getattr(candidate, "__name__", None) == endpoint_name
        ):
            return candidate
    return view_fn


def _wrap_safe_endpoint(func):
    """Wrap upstream ML SDK routes so HTTP responses keep concise error details without stack traces."""

    @functools.wraps(func)
    def _safe_handler(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except AnswerException as exc:
            detail = redact_sensitive_text(str(exc.msg or exc.__class__.__name__))
            logger.error("API AnswerException (%s): %s", exc.status, detail)
            return jsonify({"status": exc.status, "detail": detail}), exc.status
        except Exception as exc:
            detail = redact_sensitive_text(f"{exc.__class__.__name__}: {exc}")
            logger.error("API request failed: %s", detail)
            return jsonify({"status": 500, "detail": detail}), 500

    return _safe_handler


def create_app(*, initialize_model: bool = True, config_path: str | None = None):
    """Initialize Flask WSGI app with readiness-aware /health and sanitized API error handling."""
    _configure_logging()
    if initialize_model:
        initialize_runtime(config_path)

    basic_user = (os.getenv("BASIC_AUTH_USER") or os.getenv("ML_SERVER_BASIC_AUTH_USER") or "").strip() or None
    basic_pass = (os.getenv("BASIC_AUTH_PASS") or os.getenv("ML_SERVER_BASIC_AUTH_PASS") or "").strip() or None
    require_auth = os.getenv("REQUIRE_BASIC_AUTH", "false").strip().lower() in {"1", "true", "yes"}
    if bool(basic_user) != bool(basic_pass):
        raise ConfigError(
            "Both BASIC_AUTH_USER and BASIC_AUTH_PASS (or ML_SERVER_BASIC_AUTH_USER/PASS) "
            "must be set together when enabling Basic Auth."
        )
    if require_auth and not (basic_user and basic_pass):
        raise ConfigError(
            "Basic Authentication is required when REQUIRE_BASIC_AUTH=true. "
            "Set ML_SERVER_BASIC_AUTH_USER and ML_SERVER_BASIC_AUTH_PASS."
        )

    # Clear upstream module-global BASIC_AUTH before init_app so repeated test/app setups stay isolated.
    ml_api.BASIC_AUTH = None
    flask_app = init_app(
        model_class=YOLOv7MLBackend,
        basic_auth_user=basic_user,
        basic_auth_pass=basic_pass,
    )

    def _readiness_health():
        ready, payload = get_readiness_status()
        return jsonify(payload), (200 if ready else 503)

    flask_app.view_functions["health"] = _readiness_health
    if "health_alias" in flask_app.view_functions:
        flask_app.view_functions["health_alias"] = _readiness_health

    # Replace upstream exception_handler wrappers on core routes so tracebacks and query params
    # are never leaked in HTTP responses or raw stdout prints.
    for endpoint in ("_predict", "_setup", "webhook"):
        view_fn = flask_app.view_functions.get(endpoint)
        if view_fn is not None and not getattr(view_fn, "_safe_wrapped", False):
            inner_fn = _unwrap_exception_handler(view_fn, endpoint)
            wrapped = _wrap_safe_endpoint(inner_fn)
            wrapped._safe_wrapped = True  # type: ignore[attr-defined]
            flask_app.view_functions[endpoint] = wrapped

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
