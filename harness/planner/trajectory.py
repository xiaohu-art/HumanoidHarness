"""Convert between measured G1 history, local ARDY frames and 50 Hz SONIC samples."""

from functools import cache
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from adapter.sonic import BODY_NAMES
from config import DOJO


@cache
def joint_limits():
    robot = ET.parse(DOJO.g1_urdf)
    limits = [robot.find(f".//joint[@name='{name}']/limit") for name in BODY_NAMES]
    return np.array(
        [[float(row.attrib[key]) for row in limits] for key in ("lower", "upper", "velocity")]
    )


def local_history(history):
    """Use the latest measured pelvis projection and yaw as the ground frame."""
    poses = np.asarray(history, dtype=float).copy()
    rotations = Rotation.from_quat(np.roll(poses[:, 3:7], -1, axis=1))
    forward = rotations[-1].as_matrix()[:, 0]
    to_local = Rotation.from_euler("z", -np.arctan2(forward[1], forward[0]))
    poses[:, :2] -= poses[-1, :2].copy()
    poses[:, :3] = to_local.apply(poses[:, :3])
    poses[:, 3:7] = np.roll((to_local * rotations).as_quat(), 1, axis=1)
    return poses


class MotionBuffer:
    """One 25 Hz prediction following the last measurement, with no extra steps."""

    def __init__(self, qpos, names, fps, initial, steps):
        if fps != 25 or qpos.shape != ((steps + 1) // 2, 36) or not np.isfinite(qpos).all():
            raise ValueError("Expected finite 25 Hz G1 qpos[T,36]")
        if len(names) != 29 or set(names) != set(BODY_NAMES):
            raise ValueError("G1 joint names differ from the SONIC model")
        # The observation is at t=0 and ARDY predicts t=40 ms, 80 ms, ...
        angles = qpos[:, 7:][:, [names.index(name) for name in BODY_NAMES]]
        # The exporter returns principal angles. A crossing at ±pi must not become
        # a full turn in one sample. Project the continuous path onto G1 limits.
        lo, hi, speed = joint_limits()
        knots = np.unwrap(np.vstack([initial[7:], angles]), axis=0)
        np.clip(knots, lo, hi, out=knots)
        delta = speed / fps
        if np.any(np.abs(np.diff(knots, axis=0)) > delta):
            for i in range(1, len(knots)):
                knots[i] = np.clip(knots[i], knots[i - 1] - delta, knots[i - 1] + delta)
        self.q = np.repeat(knots[1:], 2, axis=0)[:steps]
        self.q[::2] = (knots[:-1] + knots[1:]) / 2
        rotations = Rotation.from_quat(np.roll(np.vstack([initial[3:7], qpos[:, 3:7]]), -1, axis=1))
        interp = Slerp(np.arange(len(knots)), rotations)
        self.quat = np.roll(interp(np.arange(1, steps + 1) / 2).as_quat(), 1, axis=1)
