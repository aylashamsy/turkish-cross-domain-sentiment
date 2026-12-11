"""Shared filesystem helpers for notebook artifacts."""

from pathlib import Path


def ensure_directory(path: Path) -> Path:
    """Create an output directory and return its path."""
    path.mkdir(parents=True, exist_ok=True)
    return path
