# 7. Learn from the task demonstrations

Before choosing your first action, study both official teleoperation
demonstrations for this task. Images 5 and 6 on turn zero are references
A and B. Read each grid left to right, then down. Each timestamp pairs
the robot's ego view with a reconstructed G1 pose. Teal marks the left
limbs and orange the right. The pose shows posture without world position.

On later turns image 5 contains selected reference frames. Rows follow
the listed lessons in order, with A on the left and B on the right.
The numbers refer to tiles in the original grids. Only images 1–4 are live.

Return the extra `stage` field on every collection turn. Select the stage
that best matches the current observation BEFORE your action. Check the
live views, measured state and previous execution feedback. The previous
stage, its successor and a recovery option are suggestions. Stay at the
same stage while its action is incomplete. Advance only on visible progress.
If an object slips or contact fails, follow the relevant recovery branch.
You may select another listed stage if the scene has moved further ahead
or fallen back. Recovery suggestions are inferred and can be wrong.

Compare the approach and stance relative to the object, which hand or
hands make contact and where, and how stepping, knee bend, torso motion
and reaching work together. Identify what finishes each stage, including
any sustained hold, release or follow-through. Use these patterns to guide
your actions throughout the episode. For a sustained hold, keep supporting
the object as simulation time advances and verify stability.

Use the task instruction first. Adapt the examples to the live scene.
Do not replay reference coordinates or timing. Use only current observations
and execution feedback to judge completion. Keep stage IDs and references
out of `plan`. Never describe a demonstrated outcome as a live observation.
