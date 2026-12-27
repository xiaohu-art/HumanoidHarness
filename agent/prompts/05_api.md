# 5. Python API

`side` is `"left"` or `"right"`. `cam` is `"ego"`, `"left_wrist"` or
`"right_wrist"`. Arguments following `*` are keyword-only.

## State and sensing

- `robot.state()` returns the current measured state dictionary.
- `robot.look()` returns a dictionary with `rgb`, `depth`, `left_wrist`
  and `right_wrist` arrays from one capture.
- `robot.find(cam, text, *, threshold=0.5)` uses SAM 3 with a visual
  description and a confidence threshold in [0, 1]. It returns masks
  in descending score order, or `[]`. Each mask exposes `id`, `cam`,
  `label`, `score`, boolean `pixels`, pixel `area`, `centroid` (u, v),
  inclusive `box` (left, top, right, bottom), `sim_time`, 3×3 `intrinsics`
  and 4×4 `camera_to_torso`.
- `robot.pixel_to_torso(u, v)` unprojects integer ego pixel coordinates
  using live depth. Scalars or broadcastable arrays return XYZ points
  with a final dimension of 3. Invalid depth produces NaN.
- `robot.torso_to_pixel(xyz)` projects torso points to ego pixel coordinates.
  The last dimension of the input is 3 and that of the output is 2.
- `robot.pointcloud(mask=None)` returns an N×3 array of valid torso points.
  An ego detection uses its saved depth. A boolean ego image mask or
  `None` uses live depth.
- `robot.hull(masks, *, voxel=0.01, bounds=((0,-0.8,-0.8),(1.6,0.8,0.8)))`
  accepts a list of individual masks of one object from distinct cameras
  at the same time. At least two are required. Bounds are two XYZ corners
  in torso metres. The result is `None` for no overlap, otherwise a hull
  with `points`, `surface`, `center`, `size`, `volume` and `clipped`.
  Points and surface are N×3 arrays of voxel centres.

## Motion

`robot.move(text=None, *, duration=1.0, velocity=None, constraints=None, joints=None, fingers=None, seed=0)`

Supply at least one motion goal. The arguments below share one duration.

- `duration` is in seconds, rounded to 20 ms steps. Range 0.02 to 180,
  minimum 0.12 for text or timed constraints.
- `text` is an English whole-body motion description. `seed` is an unsigned
  32-bit integer for motion generation.
- `velocity` is [forward m/s, left m/s, yaw rad/s]. Positive yaw turns left.
  Use either velocity or explicit root waypoints for a path.
- `joints` maps named `g1_` arm or finger joints to final angles in radians.
- `fingers` maps either or both sides to seven final angles in order
  thumb 0, 1, 2, index 0, 1, middle 0, 1. Omitted fingers retain targets.
- `constraints` accepts direct palm goals and timed keyframes together.
  A top-level `left_hand` or `right_hand` **dictionary** specifies a
  torso-frame palm goal. Use `{"position": xyz}`, `{"rotation": rpy}`,
  both fields, or `{"pose": T}` for a 4×4 transform. Rotation alone
  retains the measured palm position. `{"hold": True}` maintains the
  measured palm pose relative to the torso for this move. An unreachable
  IK goal rejects the move. Give each arm or finger a single target.

## ARDY constraints

Timed keyframes are **lists** in `constraints`. They work with or without
text. Their positions and rotations are absolute in the motion's ground frame.
Rotations use roll, pitch and yaw about fixed X, Y and Z axes. Times
`t` lie in [0, duration] within the generated clip and resolve to 25 Hz
frames. Constraints are soft. Conflicting values for the same channel
on the same frame are rejected.

- `root` is a list of `[t,x,y]` or `[t,x,y,yaw]` waypoints.
- `links` maps body link names to lists of keyframes. Supported names
  are `pelvis` and the child links of the 29 body joints in the URDF.
  The `g1_` prefix is optional. A keyframe is `[t,x,y,z]`,
  `[t,x,y,z,roll,pitch,yaw]`, or a dictionary with `t` and either or both
  of `position` (XYZ) and `rotation` (RPY).
- `left_hand`, `right_hand`, `left_foot` and `right_foot` are aliases for
  the corresponding wrist-yaw and ankle-roll link origins. They accept
  the same keyframes inside `links` or as top-level keys.
- `full_body` is a list of pose dictionaries. Each has `t` and `joints`,
  with optional pelvis `position` and `rotation`. A joint mapping accepts
  body joint names with or without `g1_`. Missing angles come from the
  current measured state. An empty mapping uses all current body angles.
  A 29-angle vector is also accepted. The alternative pose format has only
  `t` and `qpos`, a vector of pelvis XYZ, quaternion WXYZ and 29 angles.
  Both vectors follow URDF revolute joint order with finger joints omitted.

For positional constraints, missing root XY is interpolated from the
origin and supplied waypoints, then held after the last waypoint. Rotation
alone requires no root path. Full-body poses default to a pelvis height
of 0.76 m, upright with the specified heading or zero if unspecified.

## Arm kinematics

- `robot.palm_pose(side)` returns the measured 4×4 palm pose.
- `robot.solve_palm(side, target, *, max_joint_change=0.5)` returns a
  dictionary of seven joint angles or `None`. A torso XYZ target leaves
  orientation free. A 4×4 torso pose constrains position and orientation.
- `robot.solve_palms(left_target, right_target, *, max_joint_change=0.5)`
  solves both arms from one snapshot. It returns 14 joint angles in one
  dictionary or `None` if either solution is unavailable.

The solvers alone cause no motion. `max_joint_change` bounds each arm
joint's deviation from its measured angle. IK does not check collisions.

## Local calculation

`interpolate(start, end, steps)` returns evenly spaced samples excluding
the start and including the end. It accepts numbers, arrays or joint
dictionaries. Dictionary interpolation uses only the keys in `end`.
This function sends no commands.
