"""Shared lightweight utilities for gate scripts (no torch/gymnasium dependencies)."""

from __future__ import annotations

import subprocess


def get_git_commit() -> str:
    """Return short git HEAD commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"

