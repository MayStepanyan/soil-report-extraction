"""Logging setup for the CLI and the API server: one line per event, to stderr and optionally
to a file (appended)."""

from __future__ import annotations

import logging
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)-7s %(name)s  %(message)s"


def setup_logging(level: str = "info", file: Path | None = None) -> None:
    """Log to stderr and, when given, append to `file`."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if file is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(file, encoding="utf-8"))
    logging.basicConfig(
        level=level.upper(), format=FORMAT, datefmt="%Y-%m-%d %H:%M:%S", handlers=handlers
    )
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "google_genai", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
