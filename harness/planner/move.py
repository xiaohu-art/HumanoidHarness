"""Validate a move and resolve its simultaneous channels before advancing physics."""

import numpy as np
from scipy.spatial.transform import Rotation

from adapter.sonic import HAND_NAMES
from adapter.trajectory import HZ, Move
from ..kinematics.ik import palm_hold
from . import MotionError

SIDES = ("left", "right")


def vector(value, shape, label):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise MotionError(f"Expected finite {label} with shape {shape}.")
    a = a.astype(float)
    if np.any(np.abs(a) > np.finfo(np.float32).max):
        raise MotionError(f"Invalid {label}.")
    return a


def palm_target(spec, current):
    if set(spec) == {"pose"}:
        target = vector(spec["pose"], (4, 4), "palm pose")
        r = target[:3, :3]
        if not (
            np.allclose(target[3], [0, 0, 0, 1])
            and np.allclose(r.T @ r, np.eye(3), atol=1e-4)
            and np.linalg.det(r) > 0
        ):
            raise MotionError("Expected a rigid palm transform.")
        return target
    if not spec or set(spec) - {"position", "rotation"}:
        raise MotionError("Supply palm position, rotation, pose, or hold=True.")
    xyz = vector(spec.get("position", current[:3, 3]), (3,), "palm position")
    if "rotation" not in spec:
        return xyz
    current[:3, 3] = xyz
    current[:3, :3] = Rotation.from_euler("xyz", vector(spec["rotation"], (3,), "RPY")).as_matrix()
    return current


def velocity_path(velocity, duration):
    """Integrate constant body-frame speeds into local ARDY root waypoints."""
    x, y, omega = velocity
    times = np.linspace(0, duration, max(2, int(np.ceil(duration * 2)) + 1))
    yaw = times * omega
    scale = times * np.sinc(yaw / (2 * np.pi))
    c, s = scale * np.cos(yaw / 2), scale * np.sin(yaw / 2)
    return np.column_stack([times, c * x - s * y, s * x + c * y, yaw]).tolist()


def plan_move(robot, text, duration, velocity, constraints, joints, fingers, seed):
    if type(duration) not in (float, int) or not 0.02 <= duration <= 180:
        raise MotionError("duration must be 0.02 to 180 seconds.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise MotionError("Use an unsigned 32-bit integer seed.")
    if any(v is not None and not isinstance(v, dict) for v in (constraints, joints, fingers)):
        raise MotionError("constraints, joints and fingers must be dictionaries.")
    move = Move(steps=round(duration * HZ))
    spec = dict(constraints or {})
    angles = dict(joints or {})
    for side, values in (fingers or {}).items():
        if side not in SIDES:
            raise MotionError("Use left or right for fingers.")
        names = ["g1_" + name for name in HAND_NAMES if name.startswith(side)]
        if angles.keys() & set(names):
            raise MotionError(f"Duplicate {side} finger commands.")
        angles.update(zip(names, vector(values, (7,), "finger angles")))
    indices = robot.controller.indices
    for name, value in angles.items():
        i = indices.get(name, -1)
        if (
            i < 15
            or isinstance(value, bool)
            or not isinstance(value, (float, int, np.floating, np.integer))
            or not np.isfinite(float(value))
        ):
            raise MotionError("Use named G1 arm and finger joints with finite angles.")
        if not robot.controller.limits[i, 0] <= value <= robot.controller.limits[i, 1]:
            raise MotionError(f"Target outside the joint limits for {name}.")
        move.targets[i] = float(value)

    measured = robot.state()["joint_positions"]
    for side in SIDES:
        key = side + "_hand"
        if not isinstance(spec.get(key), dict):
            continue
        palm = spec.pop(key)
        arm = robot.kinematics.arms[side]
        if angles.keys() & set(arm.names):
            raise MotionError(f"Choose one target for the {side} arm.")
        if palm.get("hold") is True and len(palm) == 1:
            move.holds[indices[arm.names[0]]] = palm_hold(arm, arm.angles(measured))
        else:
            target = palm_target(palm, robot.kinematics.fk(measured, side))
            solution = robot.kinematics.ik(measured, target, side, max_joint_change=2 * np.pi)
            if solution is None:
                raise MotionError(f"The {side} palm target has no IK solution.")
            move.targets.update((indices[k], v) for k, v in solution.items())

    speeds = vector(velocity, (3,), "velocity") if velocity is not None else None
    if text is not None or spec:
        if speeds is not None:
            if "root" in spec:
                raise MotionError("Use either root waypoints or velocity for the same path.")
            spec["root"] = velocity_path(speeds, duration)
        move.clip = robot.ardy.generate(
            text if text is not None else "Follow the specified motion constraints.",
            duration,
            spec,
            seed,
            robot.control.motion_history(),
        )
    elif speeds is not None and speeds.any():
        move.velocity = speeds
    elif not move.targets and not move.holds:
        raise MotionError("Supply a motion, nonzero velocity, or a body or hand target.")
    return move
