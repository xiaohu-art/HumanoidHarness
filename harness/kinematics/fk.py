"""G1 arm forward kinematics on private MuJoCo data."""

import mujoco
import numpy as np


def palm_offset(side):
    """Fixed wrist-to-palm translation from the G1 URDF, fused by MuJoCo."""
    return np.array([0.0415, 0.003 if side == "left" else -0.003, 0.0])


class Arm:
    def __init__(self, model, data, side):
        self.model = model
        self.data = data
        self.torso = data.body("g1_torso_link")
        self.wrist = data.body(f"g1_{side}_wrist_yaw_link")
        self.palm_offset = palm_offset(side)

        joints = (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
        self.names = [f"g1_{side}_{joint}_joint" for joint in joints]
        ids = [model.joint(name).id for name in self.names]
        self.qpos_indices = model.jnt_qposadr[ids]
        self.limits = model.jnt_range[ids]

    def angles(self, joint_positions):
        return np.array([joint_positions[name] for name in self.names])

    def fk(self, angles):
        self.data.qpos[self.qpos_indices] = angles
        mujoco.mj_kinematics(self.model, self.data)
        torso_rotation = self.torso.xmat.reshape(3, 3)
        wrist_rotation = self.wrist.xmat.reshape(3, 3)
        palm_position = self.wrist.xpos + wrist_rotation @ self.palm_offset

        pose = np.eye(4)
        pose[:3, :3] = torso_rotation.T @ wrist_rotation
        pose[:3, 3] = torso_rotation.T @ (palm_position - self.torso.xpos)
        return pose
