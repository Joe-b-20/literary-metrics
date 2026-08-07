"""Structured logging helpers."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

_VALID_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_NOISY_LOGGERS = ("urllib3", "filelock", "transformers", "sentence_transformers", "httpx")


class _JsonFormatter(logging.Formatter):
    """Emit one JSON object per log line with a safely escaped message."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _normalize_level(level: str) -> int:
    name = (level or "INFO").strip().upper()
    if name not in _VALID_LEVELS:
        logging.getLogger(__name__).warning(
            "Unknown log level %r; using INFO (expected one of %s)",
            level,
            ", ".join(sorted(_VALID_LEVELS)),
        )
        return logging.INFO
    return getattr(logging, name)


def setup_logging(level: str = "INFO", *, json_logs: bool = False) -> None:
    """Configure root logging for CLI and pipeline use.

    Safe to call more than once: level is always updated, noisy third-party
    loggers are quieted, and the handler/formatter is installed only when the
    root logger has no handlers yet (so libraries that already configured
    logging are not clobbered).
    """
    root = logging.getLogger()
    numeric = _normalize_level(level)
    root.setLevel(numeric)

    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        if json_logs:
            handler.setFormatter(_JsonFormatter())
        else:
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                    datefmt="%H:%M:%S",
                )
            )
        root.addHandler(handler)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_progress(
    logger: logging.Logger,
    current: int,
    total: int,
    *,
    label: str = "progress",
    extra: dict[str, Any] | None = None,
) -> None:
    if current < 0:
        current = 0
    if total < 0:
        total = 0
    pct = (100.0 * current / total) if total else 100.0
    msg = f"{label}: {current}/{total} ({pct:.1f}%)"
    if extra:
        bits = ", ".join(f"{k}={v}" for k, v in extra.items())
        msg = f"{msg} | {bits}"
    logger.info(msg)
