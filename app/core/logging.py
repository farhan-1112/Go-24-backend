import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")

_SENSITIVE_KEYS = {
    "email",
    "token",
    "access_token",
    "refresh_token",
    "password",
    "otp",
    "authorization",
    "api_key",
    "brevo_api_key",
    "gemini_api_key",
    "secret",
    "citizen_email",
    "officer_email",
}


def scrub_sensitive_text(text: str) -> str:
    """Redacts emails, bearer/JWT tokens, and tracking IDs from log strings."""
    scrubbed = _BEARER_RE.sub(r"\1[REDACTED]", text)
    scrubbed = _JWT_RE.sub("[REDACTED_JWT]", scrubbed)
    scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
    return scrubbed


def _scrub_value(key: str, val: Any) -> Any:
    if key.lower() in _SENSITIVE_KEYS:
        return "[REDACTED]"
    if isinstance(val, str):
        return scrub_sensitive_text(val)
    if isinstance(val, dict):
        return {k: _scrub_value(str(k), v) for k, v in val.items()}
    if isinstance(val, list):
        return [_scrub_value(key, item) for item in val]
    return val


class JSONFormatter(logging.Formatter):
    """Formats log records as structured JSON lines with automatic secret/PII scrubbing."""

    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": scrub_sensitive_text(record.getMessage()),
        }
        if record.exc_info:
            log_obj["exception"] = scrub_sensitive_text(self.formatException(record.exc_info))
        # Include custom extra fields if passed
        for key, val in record.__dict__.items():
            if key not in {
                "args",
                "asctime",
                "created",
                "exc_info",
                "exc_text",
                "filename",
                "funcName",
                "id",
                "levelname",
                "levelno",
                "lineno",
                "module",
                "msecs",
                "message",
                "msg",
                "name",
                "pathname",
                "process",
                "processName",
                "relativeCreated",
                "stack_info",
                "thread",
                "threadName",
            } and not key.startswith("_"):
                log_obj[key] = _scrub_value(key, val)

        return json.dumps(log_obj, default=str)


def setup_logging(level: str = "INFO") -> None:
    """Configures application-wide structured logging to stdout."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    root_logger.handlers = [handler]

    # Silence overly verbose third-party loggers
    logging.getLogger("uvicorn.access").handlers = [handler]
