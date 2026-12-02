"""TRON2 can show motion frames without recording a video."""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from capx.envs.simulators.tron2_cube_lift import Tron2CubeLiftLowLevel


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def wait(self, delay):
        self.now += min(0.025, max(delay, 1e-8))


class CameraPreviewTest(TestCase):
    def setUp(self):
        self.clock = Clock()
        self.sim = Tron2CubeLiftLowLevel.__new__(Tron2CubeLiftLowLevel)
        self.sim._ensure_connected = Mock()
        self.sim._check_physics = Mock()
        self.sim._physics_stop = self.clock
        self.sim._record_frames = False
        self.sim._record_stride = 2
        self.sim._record_ticks = 0
        self.sim._frame_buffer = []
        self.sim.render = Mock(return_value=np.zeros((2, 3, 3), dtype=np.uint8))
        self.sim.on_frame = Mock()

    def run_motion(self, seconds):
        with patch("capx.envs.simulators.tron2_cube_lift.time.monotonic", self.clock.monotonic):
            self.sim._wait_and_record(seconds)

    def test_camera_preview_in_motion_does_not_accumulate_video(self):
        self.sim.enable_camera_preview(True)
        self.run_motion(0.61)
        self.assertEqual(self.sim.on_frame.call_count, 3)
        self.assertEqual(self.sim.render.call_count, 3)
        self.assertTrue(all(call.args[0] is self.sim.render.return_value
                            for call in self.sim.on_frame.call_args_list))
        self.assertEqual(self.sim.get_video_frame_count(), 0)
        self.sim.enable_camera_preview(False)
        self.run_motion(0.31)
        self.assertEqual(self.sim.on_frame.call_count, 3)

    def test_existing_video_sampler_takes_precedence(self):
        self.sim.enable_camera_preview(True)
        self.sim._record_frames = True
        self.sim._record_frame = Mock()
        self.run_motion(0.06)
        self.sim._record_frame.assert_called_once()
        self.sim.render.assert_not_called()

    def test_preview_failure_does_not_abort_the_motion_wait(self):
        self.sim.enable_camera_preview(True)
        self.sim.on_frame.side_effect = RuntimeError("fixture preview error")
        with self.assertLogs("capx.envs.simulators.tron2_cube_lift", level="WARNING"):
            self.run_motion(0.61)
        self.assertEqual(self.sim.on_frame.call_count, 1)
        self.assertGreaterEqual(self.clock.now, 0.61)
