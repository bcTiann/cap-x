"""Resolve trusted evaluation YAML and explicit CLI or interactive overrides."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from capx.envs.configs.loader import DictLoader
from capx.utils.experiment_paths import experiments_root


@dataclass
class LaunchArgs:
    """Command-line arguments for CaP-X evaluation.

    Defines configuration options for model querying, execution, and output.
    """

    # YAML config path (required)
    config_path: str
    """Path to the YAML configuration file defining the environment and task."""

    # Model server configuration
    server_url: str = "http://127.0.0.1:8110/chat/completions"
    """URL of the vLLM server's chat completions endpoint."""

    model: str = "google/gemini-3.1-pro-preview"
    """Name of the model to query on from the server_url."""

    temperature: float = 1.0
    """Sampling temperature for code generation (higher = more random)."""

    max_tokens: int = 2048 * 10
    """Maximum number of tokens to generate in the model response."""

    reasoning_effort: str = "medium"
    """Effort level for reasoning models (if applicable). Options: minimal, low, medium, high."""

    api_key: str | None = None
    """Optional API key for authentication with the model server."""

    # Execution configuration (can override YAML values)
    use_visual_feedback: bool | None = None
    """Whether to provide visual feedback (images) to the model during generation."""

    use_img_differencing: bool | None = None
    """Whether to provide image differencing to the model during generation."""

    use_video_differencing: bool | None = None
    """Use video-based VDM: pass a video of each turn's execution to the differencing model."""

    use_wrist_camera: bool | None = None
    """Also record and pass wrist camera video to the VDM alongside the main camera."""

    use_legacy_multi_turn_decision_prompt: bool | None = None
    """Whether to use the legacy multi-turn decision prompt."""

    visual_differencing_model: str | None = "google/gemini-3.1-pro-preview"
    """Model to use for visual differencing."""

    visual_differencing_model_server_url: str | None = (
        "http://127.0.0.1:8110/chat/completions"
    )
    """Server URL of the image differencing model."""

    visual_differencing_model_api_key: str | None = None
    """API key for authentication with the image differencing model."""

    total_trials: int | None = None
    """Total number of trials to run. Overrides the value in the YAML config."""

    num_workers: int | None = None
    """Number of parallel worker processes to use. Overrides the value in the YAML config."""

    record_video: bool | None = None
    """Whether to record and save videos of the environment execution."""

    output_dir: str | None = None
    """Directory to save trial outputs (code, logs, videos)."""

    debug: bool | None = False
    """Enable debug logging (prints full model responses)."""

    use_oracle_code: bool | None = None
    """If True, uses pre-defined oracle code instead of querying the model."""

    use_parallel_ensemble: bool | None = None
    """Whether to use parallel ensemble for the coding agent."""

    use_multimodel: bool | None = None
    """Whether to use multimodel for parallel ensembling."""

    await_user_input_each_turn: bool | None = None
    """Pause for operator input between turns in the interactive UI."""

    execution_timeout: int | None = None
    """Interactive code block timeout in seconds."""

    # Web UI configuration
    web_ui: bool | None = None
    """Launch the interactive web UI instead of running trials in headless CLI mode."""

    web_ui_port: int | None = None
    """Port for the web UI server (default 8200)."""


_CONFIG_DEFAULTS = {
    "total_trials": 10,
    "num_workers": 1,
    "record_video": False,
    "use_oracle_code": False,
    "use_visual_feedback": False,
    "use_img_differencing": False,
    "use_parallel_ensemble": False,
    "use_video_differencing": False,
    "use_wrist_camera": False,
    "use_multimodel": False,
    "web_ui": False,
    "web_ui_port": 8200,
    "await_user_input_each_turn": False,
    "execution_timeout": 180,
}
_LAUNCH_DEFAULTS = {field.name: field.default for field in fields(LaunchArgs) if field.name != "config_path"}
_PUBLIC_FIELDS = (
    "model",
    "server_url",
    "temperature",
    "max_tokens",
    "reasoning_effort",
    "use_visual_feedback",
    "use_img_differencing",
    "visual_differencing_model",
    "visual_differencing_model_server_url",
    "await_user_input_each_turn",
    "execution_timeout",
)
_SERVER_KEYS = {
    "server_url": "api_key",
    "visual_differencing_model_server_url": "visual_differencing_model_api_key",
}


def explicit_cli_values(args: LaunchArgs, argv: Sequence[str]) -> dict[str, Any]:
    """Use parsed values for supplied Tyro flags, including legacy default values."""
    names = (
        token[2:].partition("=")[0].removeprefix("no-").replace("-", "_")
        for token in argv
        if token.startswith("--")
    )
    return {name: getattr(args, name) for name in names if name in _LAUNCH_DEFAULTS}


def programmatic_overrides(args: LaunchArgs) -> dict[str, Any]:
    """Keep the legacy convention for callers passing an untracked LaunchArgs."""
    return {
        name: value for name, default in _LAUNCH_DEFAULTS.items()
        if (value := getattr(args, name, default)) != default
    }


def _public_endpoint(value: str | None) -> str | None:
    if value is None:
        return None
    parts = urlsplit(value)
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


@dataclass
class ResolvedTrialConfig:
    args: LaunchArgs
    env_factory: dict[str, Any]
    config: dict[str, Any]
    api_servers: list[dict[str, Any]] | None
    edited_endpoints: frozenset[str]

    def public_settings(self) -> dict[str, Any]:
        settings = {name: getattr(self.args, name) for name in _PUBLIC_FIELDS}
        for name in _SERVER_KEYS:
            settings[name] = _public_endpoint(settings[name])
        return settings


def resolve_trial_config(
    config_path: str,
    *,
    cli_overrides: Mapping[str, Any] | None = None,
    form_edits: Mapping[str, Any] | None = None,
) -> ResolvedTrialConfig:
    """Resolve explicit interactive edits, startup CLI arguments, YAML and defaults."""
    selected_path = str(Path(config_path).expanduser())
    yaml_config = DictLoader.load(selected_path)
    if not isinstance(yaml_config, dict) or not isinstance(yaml_config.get("env"), dict):
        raise ValueError("YAML config must contain an environment mapping under 'env'")

    values = dict(_LAUNCH_DEFAULTS)
    values.update(_CONFIG_DEFAULTS)
    yaml_names = {"total_trials": "trials"}
    for name in values:
        yaml_name = yaml_names.get(name, name)
        if yaml_name in yaml_config:
            values[name] = yaml_config[yaml_name]
    cli_overrides = cli_overrides or {}
    values.update({key: value for key, value in cli_overrides.items() if key in _LAUNCH_DEFAULTS})

    form_edits = form_edits or {}
    edited_endpoints = frozenset(
        name for name in _SERVER_KEYS if name in form_edits and form_edits[name] != values[name]
    )
    values.update({key: form_edits[key] for key in _PUBLIC_FIELDS if key in form_edits})
    for name in edited_endpoints:
        values[_SERVER_KEYS[name]] = None

    config = {name: values[name] if values[name] is not None else default
              for name, default in _CONFIG_DEFAULTS.items()}
    values.update(config)
    config.update({
        "resume_idx": yaml_config.get("resume_idx"),
        "save_multiturn_prompts": yaml_config.get("save_multiturn_prompts", False),
        "output_dir": values["output_dir"],
    })
    if cli_overrides.get("output_dir") is None and config["output_dir"]:
        output_path = Path(config["output_dir"])
        if output_path.parts[:1] == ("outputs",):
            config["output_dir"] = str(experiments_root().joinpath(*output_path.parts[1:]))

    return ResolvedTrialConfig(
        args=LaunchArgs(config_path=selected_path, **values),
        env_factory=yaml_config["env"],
        config=config,
        api_servers=yaml_config.get("api_servers"),
        edited_endpoints=edited_endpoints,
    )
