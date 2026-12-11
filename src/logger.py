"""Centralized logging configuration for the chatbot application."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys


_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str = "INFO",
    log_file: Path | str | None = None,
) -> logging.Logger:
    """Configure root application logging with console and optional rotating file output."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    app_logger = logging.getLogger("chatbot")
    app_logger.setLevel(numeric_level)
    app_logger.propagate = False

    if app_logger.handlers:
        return app_logger

    formatter = logging.Formatter(fmt=_DEFAULT_FORMAT, datefmt=_DATE_FORMAT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    app_logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_path,
                maxBytes=1_048_576,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            app_logger.addHandler(file_handler)
        except OSError as exc:
            app_logger.warning("Could not initialize log file at %s: %s", log_path, exc)

    return app_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `chatbot` namespace."""
    clean_name = name if name.startswith("chatbot") else f"chatbot.{name}"
    return logging.getLogger(clean_name)
