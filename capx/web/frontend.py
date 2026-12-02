"""Locate the bundle shared by the batch monitor and interactive UI."""

from pathlib import Path

from capx.utils.experiment_paths import REPO_ROOT


PACKAGED_DIST = Path(__file__).resolve().parent / "dist"
SOURCE_DIST = REPO_ROOT / "web-ui" / "dist"


def frontend_dist() -> Path:
    if PACKAGED_DIST.is_dir():
        return PACKAGED_DIST
    return SOURCE_DIST
