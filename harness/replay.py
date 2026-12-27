"""Read and replay one local LeRobot v3 collection without running agent code."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

from adapter import HumanoidDojoAdapter
from .dataset import FIRST, FPS, INTEGRATION, VIEWS, check_video, video_path


def read_episode(root, *, check_videos=True):
    """Validate the synchronized streams before sending any actions to SONIC."""
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    count = info["total_frames"]
    if (info["codebase_version"], info["fps"], info["total_episodes"]) != (
        "v3.0",
        FPS,
        1,
    ) or count < 1:
        raise ValueError("Expected one nonempty 50 Hz LeRobot v3 collection")
    data = pq.read_table(root / info["data_path"].format(**FIRST))
    frames = np.arange(count)
    for key in ("index", "frame_index"):
        if not np.array_equal(np.asarray(data[key]), frames):
            raise ValueError(f"Missing or duplicate frames in {key}")
    if not np.array_equal(
        np.asarray(data["timestamp"]), (frames / FPS).astype(np.float32)
    ):
        raise ValueError("Frame timestamps do not match the 50 Hz control clock")
    if check_videos:
        for view in VIEWS:
            key = f"observation.images.{view}"
            check_video(video_path(root, key), count, info["features"][key]["shape"])
    states = np.asarray(data["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(data["action"].to_pylist(), dtype=np.float32)
    for values, size in ((states, 46), (actions, 78)):
        if values.shape != (count, size) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {size}-dimensional trajectory")
    return info["humanoiddojo"], states, actions


def reset_for_replay(adapter, root):
    """Restore only the initial conditions. All later states come from physics."""
    env = adapter.env
    with np.load(Path(root) / "meta/initial.npz", allow_pickle=False) as initial:
        state, hands = initial["integration"], initial["hand_targets"]
    if (
        state.shape != (mujoco.mj_stateSize(env.model, INTEGRATION),)
        or not np.isfinite(state).all()
    ):
        raise ValueError("Incompatible starting state")
    if (
        hands.shape != adapter.controller.bridge.hand_targets.shape
        or not np.isfinite(hands).all()
    ):
        raise ValueError("Incompatible hand targets")

    def initialize(sim):
        mujoco.mj_setState(env.model, env.data, state, INTEGRATION)
        sim.controller.bridge.hand_targets[:] = hands

    adapter.reset(initialize=initialize)
    # reset() runs mj_forward to rebuild sensors and the task monitor. It also changes
    # qacc_warmstart. Restore the exact integration state before the first step.
    mujoco.mj_setState(env.model, env.data, state, INTEGRATION)


def replay(root, *, viewer=False, hold_steps=0, expected_actions=None):
    """Check each measured pre-action state against the saved float32 value."""
    scene, states, actions = read_episode(root)
    if expected_actions is not None and not np.array_equal(actions, expected_actions):
        raise ValueError("Recorded actions differ from the selected branch")
    if hold_steps < 0:
        raise ValueError("hold_steps must be nonnegative")
    max_error = 0.0
    with HumanoidDojoAdapter(
        scene=scene["scene"], task=scene["task"], viewer=viewer
    ) as sim:
        reset_for_replay(sim, root)
        for i, (state, action) in enumerate(zip(states, actions, strict=True)):
            if sim.viewer_closed:
                raise RuntimeError(f"Replay stopped before frame {i}")
            actual = sim.controller.state46()
            error = np.max(np.abs(actual - state))
            if not np.isfinite(error) or error > 1e-5:
                raise ValueError(f"State mismatch at frame {i}: {error:g}")
            max_error = max(max_error, float(error))
            sim.step_action78(action, verify_recording=True)
            if sim.controller.decoder.policy_ticks != i + 1:
                raise RuntimeError(f"Frame {i} was not executed")
        # Optional settling is separate from the source sequence and its metrics.
        held = 0
        while held < hold_steps and not sim.done:
            sim.step_action78(actions[-1])
            held += 1
        return {
            "frames": len(actions),
            "max_state_error": max_error,
            "extra_hold_steps": held,
            "outcome": sim.finish(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument(
        "--hold-steps",
        type=int,
        default=0,
        help="Repeat the last action while the task is still active",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            replay(args.dataset, viewer=args.viewer, hold_steps=args.hold_steps),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
