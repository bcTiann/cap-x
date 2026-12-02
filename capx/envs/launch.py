"""CaP-X evaluation entry point.

Usage::

    uv run --no-sync --active capx/envs/launch.py \\
        --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml

Execution flow::

    main()
      ├─ _run_web_ui()            (interactive browser mode)
      └─ _run_headless_trials()   (CLI batch mode)  [in capx.harness.runner]
           ├─ _run_trial_batch()  (sequential)
           └─ run_parallel_*()    (multi-worker)
                └─ _run_single_trial()  [in capx.harness.trial]
"""

from __future__ import annotations

import os
import time
import sys
from pathlib import Path
from typing import Any

import tyro

from capx.utils.trial_config import (
    LaunchArgs,
    ResolvedTrialConfig,
    explicit_cli_values,
    programmatic_overrides,
    resolve_trial_config,
)
from capx.web.frontend import frontend_dist

os.environ.setdefault("MUJOCO_GL", "egl")


# ---------------------------------------------------------------------------
# Web UI
# ---------------------------------------------------------------------------

def _ensure_frontend_built() -> None:
    """Auto-build the web-ui frontend if ``dist/`` is missing or stale."""
    import shutil
    import subprocess
    import sys

    project_root = Path(__file__).resolve().parent.parent.parent
    webui_dir = project_root / "web-ui"
    dist_dir = frontend_dist()

    if not webui_dir.is_dir():
        print("[web-ui] web-ui/ directory not found — skipping frontend build")
        return

    entries = (dist_dir / "index.html", dist_dir / "preview.html")
    needs_build = not all(path.is_file() for path in entries)
    if not needs_build:
        dist_mtime = min(path.stat().st_mtime for path in entries)
        sources = (*webui_dir.glob("*.html"), webui_dir / "vite.config.ts", webui_dir / "package.json")
        needs_build = any(
            path.is_file() and path.stat().st_mtime > dist_mtime
            for path in (*sources, *(webui_dir / "src").rglob("*"))
        )

    if not needs_build:
        return

    print("[web-ui] Building frontend...")
    nodeenv_dir = Path.home() / ".capx_nodeenv"
    npm_bin = nodeenv_dir / "bin" / "npm"
    node_bin = nodeenv_dir / "bin" / "node"

    if not node_bin.exists():
        nodeenv_bin = shutil.which("nodeenv")
        if nodeenv_bin is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "-q", "nodeenv"])
            nodeenv_bin = shutil.which("nodeenv")
            if nodeenv_bin is None:
                raise RuntimeError("Could not install nodeenv. Install Node.js manually.")
        nodeenv_cmd = [nodeenv_bin, "--prebuilt", "--node=20.18.1"]
        # nodeenv exits with code 2 if the target directory already exists,
        # which can happen after an interrupted install.
        if nodeenv_dir.exists():
            nodeenv_cmd.append("--force")
        subprocess.check_call([*nodeenv_cmd, str(nodeenv_dir)])

    env = {**os.environ, "PATH": f"{nodeenv_dir / 'bin'}:{os.environ.get('PATH', '')}"}
    node_modules = webui_dir / "node_modules"
    pkg_json = webui_dir / "package.json"
    if not node_modules.exists() or (pkg_json.exists() and pkg_json.stat().st_mtime > node_modules.stat().st_mtime):
        subprocess.check_call([str(npm_bin), "install"], cwd=webui_dir, env=env)
    subprocess.check_call([str(npm_bin), "run", "build"], cwd=webui_dir, env=env)
    print("[web-ui] Frontend build complete")


def _run_web_ui(trial: ResolvedTrialConfig, cli_overrides: dict[str, Any]) -> None:
    """Start the interactive web UI server."""
    import uvicorn
    from capx.web.server import create_app

    _ensure_frontend_built()
    port = trial.config["web_ui_port"]
    app = create_app(default_config_path=trial.args.config_path, cli_overrides=cli_overrides)
    print(f"\n  CaP-X Interactive Web UI: http://localhost:{port}\n")
    uvicorn.run(app, host="0.0.0.0", port=port)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args: LaunchArgs, *, cli_overrides: dict[str, Any] | None = None) -> None:
    """Load config and dispatch to web UI or headless trial execution."""
    start_time = time.time()
    if cli_overrides is None:
        cli_overrides = programmatic_overrides(args)
    trial = resolve_trial_config(args.config_path, cli_overrides=cli_overrides)

    if trial.config["web_ui"]:
        _run_web_ui(trial, cli_overrides)
        return

    from capx.harness.runner import _run_headless_trials, _start_api_servers, _stop_api_servers

    server_procs = _start_api_servers(trial.api_servers)
    try:
        _run_headless_trials(trial.args, trial.env_factory, trial.config, start_time)
    finally:
        try:
            _stop_api_servers(server_procs)
        except KeyboardInterrupt:
            sys.exit(1)


if __name__ == "__main__":
    argv = sys.argv[1:]
    args = tyro.cli(LaunchArgs, args=argv)
    main(args, cli_overrides=explicit_cli_values(args, argv))
