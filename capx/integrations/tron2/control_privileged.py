"""Privileged high-level control API for TRON2 in CaP-X."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from capx.integrations.tron2.official_client import HORIZONTAL_GRASP_QUAT_WXYZ

from .left_motion import Tron2LeftMotionApi
from .tool_observation import observe_tool, record_feedback


class Tron2ControlPrivilegedApi(Tron2LeftMotionApi):
    """High-level TRON2 dual-arm skill API backed by official Tron2_controller."""

    def functions(self) -> dict[str, Callable[..., Any]]:
        return {
            "home_pose": self.home_pose,
            "get_red_cube_pos": self.get_red_cube_pos,
            "get_left_ee_pose": self.get_left_ee_pose,
            "goto_pose_left": self.goto_pose_left,
            "goto_pose_right": self.goto_pose_right,
            "open_gripper_left": self.open_gripper_left,
            "close_gripper_left": self.close_gripper_left,
            "open_gripper_right": self.open_gripper_right,
            "close_gripper_right": self.close_gripper_right,
        }

    @observe_tool
    def home_pose(self) -> None:
        """Move both arms to the safe raised ready pose and open both grippers."""
        self._env.move_home()

    @observe_tool
    def get_red_cube_pos(self) -> np.ndarray:
        """Get the red cube's 3D center position [x, y, z] (meters) in base_Link frame.

        Returns:
            np.ndarray of shape (3,): [x, y, z] in meters relative to base_Link.
        """
        obs = self._env.get_observation()
        return np.asarray(obs["red_cube_pos_base"], dtype=np.float64)

    @observe_tool
    def goto_pose_right(
        self,
        pos: list[float] | np.ndarray,
        quat_wxyz: list[float] | np.ndarray | None = None,
        duration_sec: float = 2.0,
    ) -> bool:
        """Move the right gripper fingertip (TCP) to a target pose in base_Link frame via official MoveP.

        Args:
            pos: Target [x, y, z] position in meters relative to base_Link.
            quat_wxyz: Target orientation [w, x, y, z]. Defaults to horizontal forward grasp.
            duration_sec: Planned motion duration in seconds.
        """
        quat = HORIZONTAL_GRASP_QUAT_WXYZ if quat_wxyz is None else quat_wxyz
        response = self._env.move_arms_pose(
            right_pos=pos, right_quat_wxyz=quat, duration_sec=duration_sec, report_joint_limit=True,
        )
        record_feedback("controller_dispatch", side="right", backend="movep", result=response)
        return response.get("result") == "success"

    @observe_tool
    def open_gripper_left(self) -> None:
        """Open the left parallel gripper fully (~7.5 cm)."""
        self._env.set_gripper("left", 1.0)
        record_feedback("gripper_command", side="left", opening_fraction=1.0)

    @observe_tool
    def close_gripper_left(self) -> None:
        """Close the left parallel gripper smoothly to clamp an object."""
        self._env.set_gripper("left", 0.0)
        record_feedback("gripper_command", side="left", opening_fraction=0.0)

    @observe_tool
    def open_gripper_right(self) -> None:
        """Open the right parallel gripper fully (~7.5 cm)."""
        self._env.set_gripper("right", 1.0)
        record_feedback("gripper_command", side="right", opening_fraction=1.0)

    @observe_tool
    def close_gripper_right(self) -> None:
        """Close the right parallel gripper smoothly to clamp an object."""
        self._env.set_gripper("right", 0.0)
        record_feedback("gripper_command", side="right", opening_fraction=0.0)
