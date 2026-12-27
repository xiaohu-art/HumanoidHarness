# 4. Whole-body control

`robot.move` is the only action. Combine simultaneous goals in one call.
Each move runs at 50 Hz for its requested duration or until the episode ends.
The return value is measured state. There are no extra entry or exit steps.

{{SIMULATION_CLOCK}}

## Manipulation and posture

- Default to one-handed manipulation from approach through release.
  Look for a handle, rim, edge, or other feature one hand can grasp.
  An object wider than the hand may still have a graspable rim.
  Use both hands only if the task explicitly requires it or observations
  clearly show that one hand cannot manage the object. Do not use two
  hands merely for added stability. Always respect any hand requirements
  in the task.
- Never kneel on both knees. For low objects, squat with both feet planted
  or kneel on one knee with the other foot planted. Keep at least one
  knee off the ground throughout the descent, reach and rise.
  Avoid reaching down with straight legs and excessive torso flexion.

## Motion and continuity

Prefer continuous movement. Coordinate reaching with the approach when
practical. Avoid repeated stops and restarts, especially routine zero-velocity
pauses between short steps. Pause when needed for balance or precise contact.

English text or timed keyframes generate whole-body movement from recent
measured G1 motion. The 25 Hz prediction continues from that history.
SONIC tracks joint angles, rates and pelvis orientation. Root translation
and height guide generation. Physics determines the resulting movement.

Planar velocity alone or with direct arm and hand targets uses a continuous
gait. Consecutive velocity moves share gait context. With text or timed
keyframes, velocity instead specifies a soft path in the ground frame.
If time advances without a new move, the velocity expires.

Direct arm and palm goals share the timeline with body motion. They apply
for this move. During stationary manipulation, the last arm posture remains
available. A new gait or generated movement can move both arms freely unless
constrained. A palm hold follows the torso. Its position in the scene changes
with the torso. IK does not check collisions. Balance and contact forces
can affect tracking.

Dex3 finger targets persist until changed. They can change during any move.
The servo starts following targets at simulation time 1 second and limits
changes to 1.5 rad/s per joint. Measured angles can lag under contact.
