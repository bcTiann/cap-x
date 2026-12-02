"""Tool observations from the registered TRON2 RGB-D API using CPU fixtures."""

import base64
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from inspect import signature
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import mujoco
import numpy as np
from PIL import Image

from capx.integrations.base_api import get_api
from capx.integrations.tron2.left_motion import Tron2ServoJContactStop
from capx.integrations.tron2.official_client import LEFT_WRIST_TO_TCP_M, PROTOCOL_JOINT_NAMES
from capx.utils import execution_logger


class SimulationFixture:
    policy_camera_modalities = {"chest_d435": ("rgb", "depth"), "wrist_left": ("rgb",)}

    def __init__(self):
        links = "".join(
            f'<body name="{joint.replace("_Joint", "_Link")}" pos="0.04 0 0">'
            f'<joint name="{joint}" axis="0 0 1" range="-2 2"/>'
            '<geom type="sphere" size="0.01" mass="1"/>'
            for joint in PROTOCOL_JOINT_NAMES[:7]
        )
        self.model = mujoco.MjModel.from_xml_string(f"""
            <mujoco>
              <compiler angle="radian"/>
              <asset><mesh name="jaw" vertex="0 0 0 .01 0 0 0 .005 0 0 0 .02"/></asset>
              <worldbody>
                <body name="base_Link">
                  {links}
                   <body name="grasper_base_L_Link">
                     <body name="grasper_L_jaw_left_Link" pos="0 .02 0"><geom type="mesh" mesh="jaw"/></body>
                     <body name="grasper_L_jaw_right_Link" pos="0 -.02 0"><geom type="mesh" mesh="jaw"/></body>
                   </body>
                  {'</body>' * 7}
                </body>
              </worldbody>
            </mujoco>
        """)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[1] = 0.25
        mujoco.mj_fwdPosition(self.model, self.data)
        self.client = SimpleNamespace(get_move_pose=self.get_move_pose)
        self.cameras = []
        self.gripper = []
        self.paths = []
        self.rejected_motion = 0
        self.measurements = 0
        self.segmented = []
        self.detected = True

    def _observation_data(self):
        return self.data

    def _get_camera_obs(self, name, *, data):
        assert data is self.data
        self.cameras.append(name)
        rgb = np.full((8, 10, 3), 100 if name == "chest_d435" else 180, dtype=np.uint8)
        return {
            "images": {"rgb": rgb, "depth": np.full((8, 10), 0.65)},
            "intrinsics": np.array([[240, 0, 5], [0, 240, 4], [0, 0, 1]]),
            "pose_mat": np.eye(4),
        }

    def segment(self, rgb, *, text_prompt):
        self.segmented.append((rgb.shape, text_prompt))
        if not self.detected:
            return []
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        mask[1:6, 2:7] = True
        return [{"mask": mask, "score": 0.85}]

    def get_move_pose(self):
        self.measurements += 1
        wrist = self.model.body("wrist_roll_L_Link").id
        rotation = self.data.xmat[wrist]
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, rotation)
        position = self.data.xpos[wrist] + rotation.reshape(3, 3) @ LEFT_WRIST_TO_TCP_M
        return SimpleNamespace(left_pos=position, left_quat=quaternion)

    def move_left_joint_path(self, path, duration):
        self.paths.append((path.tolist(), duration))
        self.data.qpos[:] = path[-1]
        mujoco.mj_fwdPosition(self.model, self.data)
        return True

    def record_rejected_motion(self):
        self.rejected_motion += 1

    def set_gripper(self, side, opening):
        self.gripper.append((side, opening))


def tools_for(simulation):
    with patch("capx.integrations.tron2.control_rgbd.init_sam3", return_value=simulation.segment):
        return get_api("Tron2RgbdNoCgnHighApi")(simulation).functions()


class Tron2ToolObservationTest(TestCase):
    def exercise(self, simulation):
        tools = tools_for(simulation)
        chest = tools["observe_object"]("red cube")
        wrist = tools["observe_wrist_object"]("red cube")
        tcp = tools["make_grasp_pose"]([0.42, 0.1, 0.18], [0, 0, -1], [0, 1, 0])
        position, orientation = tools["get_left_ee_pose"]()
        check = tools["check_pose_left"](position)
        moved = tools["goto_pose_left"](position, duration_sec=0.25, stage="fixture")
        tools["open_gripper_left"]()
        tools["close_gripper_left"]()
        return chest, wrist, tcp, position.tolist(), orientation.tolist(), check, moved

    def test_registered_tools_preserve_behavior_and_emit_measured_results(self):
        unobserved, observed = SimulationFixture(), SimulationFixture()
        before, after = StringIO(), StringIO()
        with patch.dict("os.environ", {"CAPX_TRON2_LEFT_MOTION": "movej"}):
            with redirect_stdout(before):
                baseline = self.exercise(unobserved)
            events = []
            with (
                execution_logger.execution_session("rgbd-attempt"),
                execution_logger.execution_context(1, emit_callback=events.append),
                redirect_stdout(after),
            ):
                recorded = self.exercise(observed)
        self.assertEqual(recorded, baseline)
        self.assertEqual(after.getvalue(), before.getvalue())
        self.assertEqual(observed.cameras, unobserved.cameras)
        self.assertEqual(observed.segmented, unobserved.segmented)
        self.assertEqual(observed.measurements, unobserved.measurements)
        self.assertEqual(observed.paths, unobserved.paths)
        self.assertEqual(observed.gripper, [("left", 1.0), ("left", 0.0)])
        self.assertEqual(observed.gripper, unobserved.gripper)
        self.assertTrue(recorded[-2]["plan_ok"])
        self.assertTrue(recorded[-1])
        grouped = defaultdict(list)
        for event in events:
            grouped[event.tool_name].append(event)
        self.assertEqual(set(grouped), set(tools_for(observed)))
        for tool_events in grouped.values():
            started, completed = tool_events
            self.assertEqual((started.status, completed.status), ("started", "succeeded"))
            self.assertEqual(started.step_id, completed.step_id)
            self.assertEqual(completed.attempt_id, "rgbd-attempt")
            self.assertEqual(completed.block_id, "1")
        chest = grouped["observe_object"][1]
        wrist = grouped["observe_wrist_object"][1]
        for step in (chest, wrist):
            self.assertEqual(step.details["input"]["object_name"], "red cube")
            self.assertTrue(step.details["result"]["ok"])
            self.assertEqual(len(step.images), 1)
            with Image.open(BytesIO(base64.b64decode(step.images[0]))) as image:
                self.assertEqual(image.size, (10, 8))
        self.assertTrue(chest.details["result"]["views"][0]["ok"])
        plan = grouped["check_pose_left"][1]
        self.assertGreater(plan.details["feedback"][0]["waypoint_count"], 0)
        motion = grouped["goto_pose_left"][1]
        self.assertEqual(motion.details["input"]["stage"], "fixture")
        self.assertNotIn("approach_offset", motion.details["input"])
        verified = next(item for item in motion.details["feedback"] if item["operation"] == "tcp_verification")
        self.assertTrue(verified["reached"])
        self.assertLess(verified["position_error_mm"], 0.01)
        closed = grouped["close_gripper_left"][1]
        self.assertGreater(closed.details["feedback"][1]["measured_aperture_mm"], 0)
        self.assertIn("contact_center_m", signature(tools_for(observed)["make_grasp_pose"]).parameters)

    def test_rejected_tools_preserve_reasons_and_raised_errors(self):
        simulation = SimulationFixture()
        simulation.detected = False
        tools = tools_for(simulation)
        events = []
        with (
            execution_logger.execution_session("rgbd-errors"),
            execution_logger.execution_context(2, emit_callback=events.append),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
            patch.dict("os.environ", {"CAPX_TRON2_LEFT_MOTION": "movej"}),
        ):
            result = tools["observe_object"]("red cube")
            self.assertFalse(result["ok"])
            self.assertFalse(tools["goto_pose_left"]([1e200, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]))
            with self.assertRaisesRegex(ValueError, "must not be parallel"):
                tools["make_grasp_pose"]([0, 0, 0], [0, 0, 1], [0, 0, 1])
        last = {event.tool_name: event for event in events}
        self.assertEqual(last["observe_object"].status, "rejected")
        self.assertEqual(last["observe_object"].details["result"]["reason"], result["reason"])
        self.assertEqual(last["goto_pose_left"].status, "rejected")
        self.assertIn("out of range", last["goto_pose_left"].details["feedback"][0]["reason"])
        self.assertEqual(simulation.rejected_motion, 1)
        self.assertFalse(simulation.paths)
        self.assertEqual(last["make_grasp_pose"].status, "error")
        self.assertEqual(last["make_grasp_pose"].details["error"]["type"], "ValueError")

    def test_servoj_contact_stop_still_aborts_the_registered_tool(self):
        simulation = SimulationFixture()
        tools = tools_for(simulation)
        target = simulation.get_move_pose()
        stream = {"notifications": [], "error": None, "contact_stop": {
            "trigger": {"source": "fixture"}, "after": {}, "detected_during": "stream",
            "hold_sent": True, "hold_sent_monotonic_s": 0.1, "hold_target_q16_rad": [0] * 16,
            "motor_target_matched": True, "motor_target_matched_monotonic_s": 0.2,
            "hold_verified": True, "hold_notifications": [], "hold_transport_error": None,
            "hold_feedback_error": None,
        }}
        events = []
        with (
            execution_logger.execution_session("rgbd-contact"),
            execution_logger.execution_context(1, emit_callback=events.append),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
            patch.dict("os.environ", {"CAPX_TRON2_LEFT_MOTION": "servoj"}),
            patch("capx.integrations.tron2.left_motion.move_left_servoj_path", return_value=stream) as dispatch,
        ):
            with self.assertRaisesRegex(Tron2ServoJContactStop, "fixture-contact: left-arm motion aborted"):
                tools["goto_pose_left"](target.left_pos, target.left_quat, stage="fixture-contact")
        dispatch.assert_called_once()
        started, stopped = events
        self.assertEqual(started.step_id, stopped.step_id)
        self.assertEqual(stopped.status, "error")
        self.assertEqual(stopped.details["error"]["type"], "Tron2ServoJContactStop")
        self.assertEqual(stopped.details["feedback"][-1], {
            "operation": "contact_stop", "stage": "fixture-contact", "phase": "stream",
            "source": "fixture", "hold_verified": True,
        })
