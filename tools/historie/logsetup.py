"""Logging configuration shared by all historie tools."""

from __future__ import annotations

import logging
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure(tool_name: str, *, verbose: bool = False, debug: bool = False) -> None:
    """Configure root logging for a tool.

    File handler (tools/logs/<tool>.log) always logs DEBUG.
    stderr logs WARNING by default, INFO with verbose, DEBUG with debug.
    """
    stderr_level = logging.DEBUG if debug else (logging.INFO if verbose else logging.WARNING)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()

    file_handler = logging.FileHandler(LOG_DIR / f"{tool_name}.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(FORMAT))
    root.addHandler(file_handler)

    stderr_handler = logging.StreamHandler()
    stderr_handler.setLevel(stderr_level)
    stderr_handler.setFormatter(logging.Formatter(FORMAT))
    root.addHandler(stderr_handler)


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger."""
    return logging.getLogger(name)
