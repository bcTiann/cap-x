from collections.abc import Callable
from functools import lru_cache, partial
from typing import Any, ClassVar, SupportsFloat, TypeVar, abstractmethod

from gymnasium import Env

ObsType = TypeVar("ObsType")
ActType = TypeVar("ActType")


class BaseEnv(Env):
    """
    Base environment class for low level control environments.
    This is a generic environment class for low level mujoco / simulator control environments.
    It is a subclass of the Gymnasium Env class.
    """

    supports_viser: ClassVar[bool] = False
    reuse_interactive_instance: ClassVar[bool] = False
    privileged: bool = False
    max_steps: int = 999999

    @abstractmethod
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        """
        Resets the environment to an initial internal state, returning an initial observation and info.
        Args:
            seed: The seed to reset the environment with.
            options: The options to reset the environment with.
        Returns:
            tuple: A tuple containing the observation and info.
        """
        raise NotImplementedError

    @abstractmethod
    def step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """
        Takes a step in the environment with the given action.
        Here we assume the action is the low level control actions (joint position, gripper position, etc.)
        Args:
            action: The action to take in the environment.
        Returns:
            tuple: A tuple containing the observation, reward, terminated, truncated, and info.
        """
        raise NotImplementedError

    @abstractmethod
    def get_observation(self) -> ObsType:
        """
        Gets the observation of the environment.
        Returns:
            ObsType: The observation of the environment.
        """
        raise NotImplementedError

    @abstractmethod
    def compute_reward(self) -> SupportsFloat:
        """
        Computes the reward of the environment.
        Returns:
            SupportsFloat: The reward of the environment.
        """
        raise NotImplementedError

    @abstractmethod
    def task_completed(self) -> bool:
        """
        Checks if the task is completed.
        Returns:
            bool: True if the task is completed, False otherwise.
        """
        raise NotImplementedError


# Use user's BaseEnv for low-level envs

_ENV_FACTORIES: dict[str, Callable[..., BaseEnv]] = {}


def register_env(name: str, factory: Callable[..., BaseEnv]) -> None:
    _ENV_FACTORIES[name] = factory


def _factory_type(factory: Callable[..., BaseEnv]) -> Callable[..., BaseEnv]:
    while isinstance(factory, partial):
        factory = factory.func
    return factory


def supports_viser(factory: Callable[..., BaseEnv]) -> bool:
    """Check a simulator's declared 3D capability before starting it."""
    return getattr(_factory_type(factory), "supports_viser", False) is True


def _registered_env(name: str) -> Callable[..., BaseEnv]:
    try:
        return _ENV_FACTORIES[name]
    except KeyError:
        raise KeyError(f"Environment '{name}' not registered") from None


@lru_cache(maxsize=256)
def get_env(name: str, privileged: bool = False, enable_render: bool = False, viser_debug: bool = False) -> BaseEnv:
    return _registered_env(name)(privileged=privileged, enable_render=enable_render, viser_debug=viser_debug)


def create_interactive_env(name: str, privileged: bool = False) -> BaseEnv:
    """Create a session simulator or borrow a persistent hardware adapter."""
    factory = _registered_env(name)
    viser = supports_viser(factory)
    if getattr(_factory_type(factory), "reuse_interactive_instance", False):
        return get_env(name, privileged=privileged, enable_render=True, viser_debug=viser)
    return factory(privileged=privileged, enable_render=True, viser_debug=viser)


def list_envs() -> list[str]:
    return list(_ENV_FACTORIES.keys())


__all__ = [
    "BaseEnv",
    "register_env",
    "get_env",
    "create_interactive_env",
    "supports_viser",
    "list_envs",
]
