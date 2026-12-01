"""Paths owned by a checkout and by its external experiment store."""

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def experiments_root() -> Path:
    configured = os.environ.get("CAPX_EXPERIMENTS")
    if configured:
        return Path(configured).expanduser().resolve()
    return REPO_ROOT.parent / "Cap-X-experiments"
