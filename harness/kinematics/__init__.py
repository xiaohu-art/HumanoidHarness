"""Torso-relative G1 palm kinematics from named joint observations."""

import mujoco
import numpy as np

from .fk import Arm
from .ik import solve_ik


class Kinematics:
    def __init__(self, model: mujoco.MjModel):
        data = mujoco.MjData(model)
        self.arms = {side: Arm(model, data, side) for side in ("left", "right")}

    def fk(self, joint_positions: dict[str, float], side: str) -> np.ndarray:
        """Return the 4x4 transform from the palm frame to the torso frame."""
        arm = self.arms[side]
        return arm.fk(arm.angles(joint_positions))

    def ik(
        self,
        joint_positions: dict[str, float],
        target_pose,
        side: str,
        *,
        max_joint_change: float = 0.5,
    ) -> dict[str, float] | None:
        """Return seven joint targets or None for an unsolved torso-frame pose or xyz."""
        arm = self.arms[side]
        return solve_ik(arm, arm.angles(joint_positions), target_pose, max_joint_change)
