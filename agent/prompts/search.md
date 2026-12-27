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
If contact fails, use the recovery suggestion to plan a better retry.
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

# 8. Search and rewind

Choose one candidate for the next physical goal. Keep the move short enough
to check the key contact or handoff in the next observation. Use the wrist
views when the ego view hides a grasp. Review the latest result before
building on it. Verify that a grasp actually held through lifting, a push
used the intended contact and carried objects stayed supported.

- To continue, set `rewind_to` to null and supply executable `code`. A turn
  that moves the robot automatically creates a checkpoint just before it.
  Observation alone needs no checkpoint.
- If a candidate misses, knocks an object away, loses contact or takes an
  unnecessary detour, discard it. Pick a turn number from `search.checkpoints`
  and set `rewind_to` to that integer. Set `code` to an empty string and
  `plan` to null. Explain the observed problem briefly in `content`.
  The selected turn and every later movement will be undone.
- A rewind consumes one turn. The next observation includes `search.restored`
  with the restored turn, stage and frame. Python variables, functions and
  masks have been cleared. Reobserve the scene and try a different approach.
  If variants keep failing, backtrack to the earlier stage that set up the
  difficulty. Never reuse evidence from discarded movements as a current fact.
- The host also rewinds a movement if its cell errors or the task ends
  unsuccessfully. A retry label should describe only the visible situation
  and next physical goal on the restored branch. Keep search details out of it.

Only the environment can declare success. There is no finish action.
