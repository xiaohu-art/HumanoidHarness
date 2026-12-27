"""Bounded single-arm inverse kinematics for a G1 palm."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def solve_ik(arm, initial, target_pose, max_joint_change):
    target = np.asarray(target_pose, dtype=float)
    position_only = target.shape == (3,)
    position = target if position_only else target[:3, 3]
    lower = np.maximum(arm.limits[:, 0], initial - max_joint_change)
    upper = np.minimum(arm.limits[:, 1], initial + max_joint_change)

    def residual(angles):
        pose = arm.fk(angles)
        error = pose[:3, 3] - position
        if not position_only:
            rotation = target[:3, :3].T @ pose[:3, :3]
            error = np.r_[error, Rotation.from_matrix(rotation).as_rotvec()]
        # Prefer nearby solutions when several joint configurations fit.
        return np.r_[error, 1e-4 * (angles - initial)]

    result = least_squares(
        residual,
        np.clip(initial, lower, upper),
        bounds=(lower, upper),
        method="dogbox",
        max_nfev=200,
    )
    # A constrained minimum can still miss the requested pose.
    if np.linalg.norm(result.fun[:3]) > 0.001:
        return None
    if not position_only and np.linalg.norm(result.fun[3:6]) > 0.01:
        return None
    return dict(zip(arm.names, result.x.tolist()))


def palm_hold(arm, initial):
    """Keep the current torso-relative palm pose, leaving one elbow DOF for gait."""
    target = arm.fk(initial)

    def error(angles):
        pose = arm.fk(angles)
        return np.r_[
            pose[:3, 3] - target[:3, 3],
            Rotation.from_matrix(target[:3, :3].T @ pose[:3, :3]).as_rotvec(),
        ]

    jac = np.column_stack([error(initial + delta) for delta in 1e-5 * np.eye(7)]) / 1e-5
    tangent = np.linalg.svd(jac)[2][-1]
    # Fit a small local curve of valid configurations once, outside the servo loop.
    offsets = np.linspace(-0.16, 0.16, 5)
    samples = []
    for offset in offsets:
        seed = np.clip(initial + offset * tangent, *arm.limits.T)
        solution = solve_ik(arm, seed, target, 0.2) if offset else None
        samples.append(arm.angles(solution) if solution else initial)
    samples = np.asarray(samples)

    anchor = None

    def project(planned):
        # Respond to variations in the free arm swing, without changing the grasp.
        nonlocal anchor
        if anchor is None:
            anchor = planned[0, 0].copy()
        u = (planned - anchor) @ tangent
        return np.stack([np.interp(u, offsets, row) for row in samples.T], axis=-1)

    return project
