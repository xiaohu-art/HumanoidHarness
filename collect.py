"""Search for a successful Full40 demonstration, record it and verify replay."""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Full40 task ID, e.g. H07")
    parser.add_argument(
        "--max-turns", type=int, default=50, help="Total Codex turns including retries"
    )
    args = parser.parse_args()
    if args.max_turns < 1:
        parser.error("--max-turns must be positive")
    os.environ.setdefault("MUJOCO_GL", "egl")

    from adapter.task_eval import TASKS
    from agent import Agent
    from harness.search import collect

    if args.task not in TASKS:
        parser.error(f"Unknown task {args.task}")
    result = collect(args.task, Agent(search=True), max_turns=args.max_turns)
    print(json.dumps(result, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    from config import use_sim_python

    use_sim_python()
    raise SystemExit(main())
