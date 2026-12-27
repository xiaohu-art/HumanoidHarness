# 6. Feedback and completion

The first message contains the task. Each turn includes four live views and
an observation with `turn` (starting at zero), `state`, `output` and `error`.
The state and live views belong to the current snapshot. Output and errors
refer to the preceding Python execution.

## Measured state

| Field | Meaning |
| --- | --- |
| `sim_time` | Elapsed simulation time in seconds |
| `mode` | SONIC controller mode at capture |
| `base_angular_velocity` | Pelvis gyroscope vector in rad/s |
| `imu_acceleration` | Pelvis accelerometer vector in m/s² |
| `projected_gravity` | Unit downward direction expressed in the pelvis frame |
| `joint_positions` | Measured joint angles by name in radians |
| `joint_velocities` | Measured joint rates by name in rad/s |

The interface provides no direct object poses, contact forces, grasp
flags or task scores. A command returning successfully confirms execution
only. Actual physical outcomes are observable through the images and
measured state.

## Execution result

`output` contains captured text up to 65,536 characters. `error` is null on
normal return. A Python error ends that turn's code. Earlier assignments,
commands, object motion and elapsed simulation time are not rolled back.

When the goal appears achieved, preserve it through a stable follow-through
using `robot.move`. Keep supporting a held object or keep hands clear after
release. In collection, repeated observations alone cannot advance time.
If you still receive turns, check the target, placement, release and stability
against the instruction. Correct any remaining error or recover from a failed
attempt without disturbing a correct result.
