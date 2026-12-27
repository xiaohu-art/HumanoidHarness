"""Evaluate a Full40 task in real time with the local Codex agent."""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Full40 task ID, e.g. H01")
    parser.add_argument("--viewer", action="store_true", help="Open the MuJoCo viewer")
    parser.add_argument(
        "--viser", action="store_true", help="Stream ego, wrist and FK views to Viser"
    )
    parser.add_argument(
        "--max-turns", type=int, default=50, help="Maximum policy turns"
    )
    args = parser.parse_args()

    # MuJoCo chooses its offscreen backend at import time.
    if not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")

    from adapter import HumanoidDojoAdapter
    from agent import Agent
    from harness import Runner

    with HumanoidDojoAdapter(task=args.task, viewer=args.viewer) as adapter:
        result = Runner(adapter).run(
            Agent(),
            rgbd=True,
            max_turns=args.max_turns,
            viser=args.viser,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    from config import use_sim_python

    use_sim_python()
    main()
