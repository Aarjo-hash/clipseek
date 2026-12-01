"""Structured logging for the pipeline.

Usage:
    from clipseek.log import get_logger
    log = get_logger(__name__)
    log.info("indexed %d chunks from %d videos", n_chunks, n_videos)

Call setup_logging() once in the CLI entry point to configure format and level.
"""
from __future__ import annotations

import logging
import sys


_CONFIGURED = False


def setup_logging(level: str = "INFO", quiet: bool = False) -> None:
    """Configure the clipseek logger hierarchy.

    Call once at process start. Subsequent calls are no-ops.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    root = logging.getLogger("clipseek")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    if quiet:
        return  # no handler → library mode

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s │ %(name)-28s │ %(levelname)-5s │ %(message)s",
        datefmt="%H:%M:%S",
    ))
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the clipseek hierarchy."""
    if not name.startswith("clipseek"):
        name = f"clipseek.{name}"
    return logging.getLogger(name)
