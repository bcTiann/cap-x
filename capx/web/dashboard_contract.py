"""Identity shared by the dashboard and the batch launcher."""

from pathlib import Path

DASHBOARD_PORT = 8120
DASHBOARD_HEALTH_PATH = "/health"
DASHBOARD_PROTOCOL = "capx-dashboard/attempts-v1"
LEGACY_DASHBOARD_PROTOCOL = "capx-dashboard/legacy-v1"


def dashboard_identity(runs_dir: Path | str, *, legacy: bool = False) -> dict[str, str]:
    """Describe the loopback server's API contract and canonical run root."""
    return {
        "protocol": LEGACY_DASHBOARD_PROTOCOL if legacy else DASHBOARD_PROTOCOL,
        "runs_dir": str(Path(runs_dir).expanduser().resolve()),
    }
