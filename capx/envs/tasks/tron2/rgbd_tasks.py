"""TRON2 tabletop tasks using measured RGB-D geometry and explicit TCP moves."""

from capx.envs.tasks.base import CodeExecEnvConfig, CodeExecutionEnvBase


_OBSERVATION = """Coordinates are in meters in base_Link. +X is forward, +Y is left, +Z is up.
Left refers to the robot's own left side. The `*_left` APIs refer to the
arm attached at the +Y shoulder.
The fully open simulated gripper has a nominal inner gap of about 78 mm.

Call `reading = observe_object("red cube")` and check `reading["ok"]`.
`reading["bounds_midpoint_m"]` estimates the center of its visible surfaces.
`reading["visible_extent_m"]` estimates their span along the base-frame axes.
Nearby background depth can help interpret the surface but may include other objects.
"""

_WRIST_OBSERVATION = """Use chest RGB-D from `observe_object` for metric localization.
If available, inspect the left-wrist RGB image for the last few centimeters of
approach, jaw alignment, and release. For a pixel measurement, print
`observe_wrist_object("red cube")` and check `ok`. The wrist reports 2D
visibility. Use chest depth when judging distance, lift height, or placement.
"""

_MOTION = """Choose your own desired point between the finger pads, the direction the fingers
extend, and the direction across the jaws. The two directions are XYZ vectors in
base_Link. Convert the geometry into a TCP pose with this Python interface:

    tcp_xyz, quat_wxyz = make_grasp_pose(contact_center_m, finger_direction, jaw_direction)

The converter returns the tool origin (TCP) and orientation as a pair.
Use both outputs to target the chosen pad midpoint. Choose the approach,
contact, and lift waypoints that suit your chosen geometry. Open the jaws
before entering the grasp.
Log the chosen directions and label each motion with a descriptive `stage=`.
Use `check_pose_left(pos, quat_wxyz)` to test candidates without moving the arm.
You may query alternatives in the same code block when `plan_ok` is False.
Check the result of every actual `goto_pose_left` before continuing. If that
move is rejected or misses its target, let this block end normally so the next
turn can use the logs and the measured robot state to revise the policy.

Use the listed observation and control APIs. Return runnable Python, including
the call that runs your plan if you define a function. Import numpy if needed.
"""


_V2_SPECIFICATION = """
TRON2 specifications and coordinate contracts:
- The controller's left wrist pitch and roll limits are both [-0.7505, +0.7505] radians (about ±43 degrees). The local planner reserves 0.006 radians inside each limit.
- `get_left_ee_pose()` and `goto_pose_left()` use the same fixed tool origin (TCP). XYZ is in meters in `base_Link`. The WXYZ quaternion represents the rotation `R` from the tool frame into `base_Link`.
- In `base_Link`, the finger direction is `R @ [0, 0, -1]` and the signed jaw axis is `R @ [0, 1, 0]`. Reversing `jaw_direction` rotates the tool by 180 degrees about the unchanged finger direction.
- `make_grasp_pose()` uses a fixed pad midpoint calibrated at a 50 mm jaw opening. Its offset from the TCP is approximately `[0.00214, 0, -0.01509]` m in the tool frame. In `base_Link`, the nominal pad midpoint is `tcp_xyz + R @ offset`. The conversion to `tcp_xyz` already accounts for this offset. The physical pad midpoint moves as the jaws open.
- The simulated gripper's farthest jaw collision point along TCP-local `-Z` is 49.5 mm from the TCP at full opening and 53.7 mm at a 50 mm jaw gap.
"""


class _Tron2RgbdCodeEnv(CodeExecutionEnvBase):
    def __init__(self, cfg: CodeExecEnvConfig, *, prompt_variant: str = "v1") -> None:
        if prompt_variant not in {"v1", "v2"}:
            raise ValueError(f"Unknown TRON2 prompt variant {prompt_variant!r}")
        if prompt_variant == "v2":
            self.prompt = self.prompt + _V2_SPECIFICATION
        super().__init__(cfg)

    def _get_complete_prompt(self) -> str:
        prompt = super()._get_complete_prompt()
        modalities = getattr(self.low_level_env, "policy_camera_modalities", None) or {}
        if "rgb" in modalities.get("wrist_left", ()):
            return prompt + "\n\n" + _WRIST_OBSERVATION
        return prompt


class Tron2CubeLiftRgbdCodeEnv(_Tron2RgbdCodeEnv):
    """Evaluate a policy that chooses contact geometry and explicit TCP moves."""

    task_goal = "Lift the red cube at least 10 cm with the left arm."
    prompt = (
        """Control the left arm of the LimX TRON2. Pick up the red cube and
leave it held at least 10 cm above its initial height. The height criterion
applies to the red cube itself.

""" + _OBSERVATION + """Before declaring completion, call `observe_object("red cube")` again and verify
that the cube's Z increased by at least 0.10 m using comparable before-and-after
RGB-D observations with `ok=True`. The TCP height and jaw opening alone cannot
confirm a successful lift.

""" + _MOTION
    )


class Tron2CubeStackRgbdCodeEnv(_Tron2RgbdCodeEnv):
    """Run the CaP-X cube stacking goal with the TRON2 RGB-D API."""

    task_goal = "Place the red cube on top of the green cube with the left arm, then open the gripper."
    prompt = (
        """Control the left arm of the LimX TRON2. Place the red cube on top of the
green cube and then open the gripper. At completion the red cube should be
resting on the green cube with the gripper clear.

""" + _OBSERVATION + """Use `observe_object("green cube")` to locate the destination from RGB-D.
After release, use the observed positions of the cubes to check whether the
red cube remains stacked. A measured jaw opening reports jaw separation.
Use observed cube motion to confirm that the cube moved with the arm.

""" + _MOTION
    )
