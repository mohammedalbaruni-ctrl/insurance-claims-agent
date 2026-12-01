"""Structured JSON logging with a request id carried through every log line.

Each HTTP request gets an id; graph nodes and tool calls log with that id and
their duration, so one conversation turn can be traced end to end.
"""
import contextvars
import json
import logging
import time
from contextlib import contextmanager

from app.redact import redact

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "msg": redact(record.getMessage()),
        }
        if record.exc_info:
            payload["error"] = redact(self.formatException(record.exc_info).splitlines()[-1])
        extra = getattr(record, "fields", None)
        if extra:
            payload.update({k: redact(v) if isinstance(v, str) else v for k, v in extra.items()})
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel("WARNING")


@contextmanager
def span(logger: logging.Logger, name: str, **fields):
    """Log how long a step took, and whether it failed."""
    start = time.perf_counter()
    try:
        yield
    except Exception:
        ms = round((time.perf_counter() - start) * 1000, 1)
        logger.exception("span failed", extra={"fields": {"span": name, "ms": ms, **fields}})
        raise
    ms = round((time.perf_counter() - start) * 1000, 1)
    logger.info("span", extra={"fields": {"span": name, "ms": ms, **fields}})
