"""Interactive view selection does not change cached headless simulator behavior."""

from collections import Counter
from functools import partial
from unittest import TestCase

import numpy as np

from capx.envs.base import BaseEnv, get_env, register_env
from capx.envs.configs.instantiate import instantiate
from capx.envs.tasks.base import CodeExecEnvConfig, CodeExecutionEnvBase, interactive_env_factory


class CameraSimulator(BaseEnv):
    def __init__(self, privileged=False, enable_render=False, viser_debug=False):
        self.privileged = privileged
        self.enable_render = enable_render
        self.viser_debug = viser_debug
        self.calls = Counter()

    def reset(self, *, seed=None, options=None):
        return self.get_observation(), {}

    def step(self, action):
        raise AssertionError("The code environment drives simulator helpers, not low-level step.")

    def get_observation(self):
        return {}

    def compute_reward(self):
        return 0.5

    def task_completed(self):
        return False

    def render(self, mode="rgb_array"):
        self.calls["render"] += 1
        return np.ones((2, 3, 3), dtype=np.uint8)

    def close(self):
        self.calls["close"] += 1


class Viser:
    def __init__(self, counter):
        self.counter = counter

    def get_port(self):
        return 9081

    def stop(self):
        self.counter["stop"] += 1


class ViserSimulator(CameraSimulator):
    supports_viser = True

    def __init__(self, privileged=False, enable_render=False, viser_debug=False):
        super().__init__(privileged, enable_render, viser_debug)
        if viser_debug:
            self.viser_server = Viser(self.calls)

    def _update_viser_server(self):
        self.calls["update"] += 1


class BorrowedSimulator(ViserSimulator):
    reuse_interactive_instance = True


class InteractiveVisualizationTest(TestCase):
    def setUp(self):
        register_env("interactive-camera-fixture", CameraSimulator)
        register_env("interactive-viser-fixture", partial(ViserSimulator))
        register_env("interactive-borrowed-fixture", BorrowedSimulator)

    def test_camera_only_uses_fresh_rendering_and_safe_task_step(self):
        headless = get_env("interactive-camera-fixture")
        first = CodeExecutionEnvBase(CodeExecEnvConfig("interactive-camera-fixture", [], interactive=True))
        second = CodeExecutionEnvBase(CodeExecEnvConfig("interactive-camera-fixture", [], interactive=True))
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        self.assertIsNot(first.low_level_env, second.low_level_env)
        self.assertIsNot(first.low_level_env, headless)
        self.assertIs(get_env("interactive-camera-fixture"), headless)
        self.assertFalse(headless.enable_render)
        self.assertTrue(first.low_level_env.enable_render)
        self.assertFalse(first.low_level_env.viser_debug)
        self.assertEqual(first.visualization_mode, "camera")
        self.assertIsNone(first.viser_port)
        self.assertEqual(first.render().shape, (2, 3, 3))
        self.assertEqual(first.step("RESULT = 1")[1], 0.5)
        first.close()
        first.close()
        self.assertEqual(first.low_level_env.calls["close"], 1)
        self.assertEqual(headless.calls["close"], 0)

    def test_registered_and_inline_viser_enable_capability_and_release_viewer(self):
        factory = {"_target_": CodeExecutionEnvBase, "cfg": {
            "_target_": CodeExecEnvConfig, "apis": [], "low_level": {"_target_": ViserSimulator, "viser_debug": False},
        }}
        cloned = interactive_env_factory(factory)
        self.assertFalse(factory["cfg"]["low_level"]["viser_debug"])
        self.assertNotIn("interactive", factory["cfg"])
        envs = [
            CodeExecutionEnvBase(CodeExecEnvConfig("interactive-viser-fixture", [], interactive=True)),
            instantiate(cloned),
        ]
        for env in envs:
            with self.subTest(env=env):
                self.assertEqual((env.visualization_mode, env.viser_port), ("viser", 9081))
                self.assertTrue(env.low_level_env.enable_render)
                env.step("RESULT = 1")
                self.assertEqual(env.low_level_env.calls["update"], 1)
                env.close()
                env.close()
                self.assertEqual(env.low_level_env.calls, Counter(update=1, stop=1, close=1))
                self.assertIsNone(env.viser_port)

    def test_headless_missing_viser_callback_does_not_break_execution(self):
        low = CameraSimulator(viser_debug=True)
        env = CodeExecutionEnvBase(CodeExecEnvConfig(low, []))
        self.assertEqual(env.step("RESULT = 1")[1], 0.5)
        env.close()
        self.assertEqual(low.calls["close"], 0)

    def test_interactive_failure_releases_the_new_viewer(self):
        low = ViserSimulator(viser_debug=True)
        with self.assertRaises(KeyError):
            CodeExecutionEnvBase(CodeExecEnvConfig(low, ["missing-interactive-fixture-api"], interactive=True))
        self.assertEqual(low.calls, Counter(stop=1, close=1))

    def test_persistent_hardware_adapter_is_borrowed(self):
        cfg = CodeExecEnvConfig("interactive-borrowed-fixture", [], interactive=True)
        first = CodeExecutionEnvBase(cfg)
        second = CodeExecutionEnvBase(cfg)
        self.assertIs(first.low_level_env, second.low_level_env)
        self.assertEqual(first.viser_port, 9081)
        first.close()
        self.assertEqual(first.low_level_env.calls["stop"], 0)
        self.assertEqual(second.viser_port, 9081)
