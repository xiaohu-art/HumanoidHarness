# 2. G1 body and reference frames

G1 has a floating pelvis and 43 actuated joints. The 29 body joints span
the legs, waist and arms. Each seven-joint arm ends in a Dex3 hand with
three thumb joints, two index joints and two middle finger joints.

## Frames and units

Distances are in metres, angles in radians and time in seconds. The torso
frame is attached to `torso_link`, with +X forward, +Y left and +Z up.
Its origin and axes move with the body. A fixed point in the scene can have
different torso coordinates at different times.

Camera geometry and palm IK use the torso frame. A palm pose is a 4×4
transform from palm to torso. `pose[:3, 3]` gives the palm origin and
the columns of `pose[:3, :3]` give the palm axes in torso coordinates.
Extended fingers point along
local +X. The palm origin in the wrist-yaw frame is
`[0.0415, 0.003, 0]` on the left and `[0.0415, -0.003, 0]` on the right.

ARDY uses a separate frame fixed to the ground for each motion. Its origin
is the starting pelvis projection on the floor. Its +X follows the starting
heading, +Y points left and +Z points up. Mapping a torso-frame palm pose
to an ARDY wrist target involves both the frame transform and palm offset.

## Joint names and geometry

State and direct joint commands use the URDF joint names prefixed with
`g1_`. The left index and middle fingers curl toward negative angles,
the right toward positive angles. Zero straightens those fingers.
Thumb axes and limits vary by joint.

The following kinematic URDF describes the robot at zero joint angles.
Each joint origin is relative to its parent, the axis is expressed in the
joint frame, and fixed joints encode rigid offsets. This tree provides
kinematics and joint limits. It omits collision geometry and scene objects.

```xml
{{G1_URDF}}
```
