"""Persist robot episodes and their decision turns for Fast-RUA training."""

from datetime import datetime, timezone
from itertools import count
import json
from pathlib import Path

import mujoco
from PIL import Image

from config import ROLLOUTS

IMAGE_FIELDS = {
    "rgb": "image",
    "left_wrist": "left_wrist_image",
    "right_wrist": "right_wrist_image",
    "fk": "fk_image",
}


def new_episode_directory(parent: Path) -> Path:
    """Reserve a numbered directory without overwriting concurrent runs."""
    suffixes = (p.name.removeprefix("episode_") for p in parent.glob("episode_*"))
    last = max((int(s) for s in suffixes if s.isdigit()), default=0)
    for number in count(last + 1):
        directory = parent / f"episode_{number:05d}"
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            continue
        return directory


class Recorder:
    """Save each observation before inference and each cell after execution."""

    def __init__(self, root=ROLLOUTS):
        self.root = Path(root).resolve()

    def write_json(self, name, data):
        path = self.directory / name
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        pending.replace(path)

    def start_episode(self, adapter, policy, *, mode="evaluation"):
        task = adapter.task_id or adapter.env.scene
        self.directory = new_episode_directory(self.root / task)
        (self.directory / "pictures").mkdir()
        (self.directory / "cells.jsonl").touch()
        self.turns = []
        self.metadata = {
            "episode": self.directory.name,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "task": task,
            "mode": mode,
            "instruction": adapter.instruction,
            "scene": adapter.env.scene,
            "mujoco_version": mujoco.__version__,
            "control_period": adapter.control_period,
            "action_runtime": "bubblewrap+seccomp",
            "model": getattr(policy, "model", None),
            "prompt": getattr(policy, "prompt", ""),
            "thread_id": None,
        }
        self.transcript = [{"role": "system", "content": self.metadata["prompt"]}]
        self.write_json("metadata.json", self.metadata)
        self.write_json("transcript.json", self.transcript)

    def record_session(self, thread_id, stage=None):
        if thread_id == self.metadata["thread_id"] and stage is None:
            return
        self.metadata["thread_id"] = thread_id
        if stage is not None:
            self.metadata.setdefault("experience_stages", []).append(
                {"turn": self.turn - 1, "stage": stage}
            )
        self.write_json("metadata.json", self.metadata)

    def record_observation(self, feedback) -> dict[str, Path | None]:
        index = feedback["turn"]
        self.turn = index + 1
        self.observation_time = feedback["state"]["sim_time"]
        observation = {"turn": index, "state": feedback["state"]}
        if index == 0:
            observation["instruction"] = feedback["instruction"]
        content = [
            {"type": "text", "text": json.dumps(observation, ensure_ascii=False)}
        ]
        self.pictures = dict.fromkeys(IMAGE_FIELDS.values())
        if feedback["frame"] is not None:
            for view, field in IMAGE_FIELDS.items():
                suffix = "" if view == "rgb" else f"_{view}"
                file = f"pictures/{index:03d}{suffix}.png"
                Image.fromarray(feedback["frame"][view]).save(self.directory / file)
                self.pictures[field] = file
                content.append({"type": "picture", "file": file})
        self.transcript.append({"role": "user", "content": content})
        self.write_json("transcript.json", self.transcript)
        return {
            f"{field}_path": self.directory / file if file else None
            for field, file in self.pictures.items()
        }

    def record_action(self, code, *, content, plan=None, discarded=False):
        # Only executed Python calls are eligible for action supervision.
        self.action_summary = content
        self.plan = plan
        message = {"role": "assistant", "content": content, "plan": plan}
        if discarded:
            message.update(discarded=True, code=code)
        else:
            self.call_id = f"call_{self.turn:04d}"
            call = {
                "id": self.call_id,
                "type": "function",
                "function": {"name": "python", "arguments": {"code": code}},
            }
            message["tool_calls"] = [call]
        self.transcript.append(message)
        self.write_json("transcript.json", self.transcript)

    def record_execution(self, code, output, error, start, end):
        # Fast-RUA matches cell errors to one-based assistant turns.
        action = {
            "content": self.action_summary,
            "plan": self.plan,
            "code": code,
            "output": output,
            "error": error,
        }
        cell = {
            "turn": self.turn,
            **self.pictures,
            "observation_time": self.observation_time,
            "execution_start_time": start,
            "execution_end_time": end,
            **action,
        }
        with (self.directory / "cells.jsonl").open("a") as stream:
            stream.write(json.dumps(cell, ensure_ascii=False) + "\n")
        self.turns.append({**action, "sim_time": end})
        self.transcript.append(
            {
                "role": "tool",
                "tool_call_id": self.call_id,
                "content": json.dumps(
                    {"output": output, "error": error}, ensure_ascii=False
                ),
            }
        )
        self.write_json("transcript.json", self.transcript)

    def finish_episode(self, reason, state, outcome, error=None, *, dataset=None):
        valid = error is None and (outcome is None or outcome["status"] != "INVALID")
        result = {
            "bench": "HumanoidDojo",
            "task": self.metadata["task"],
            "thread_id": self.metadata["thread_id"],
            "stop_reason": reason,
            "infrastructure_valid": valid,
            "success": outcome["success"] if valid and outcome else None,
            "state": state,
            "outcome": outcome,
            "error": error,
        }
        if dataset is not None:
            result["dataset"] = str(dataset.root) if dataset.published else None
            result["whole_body_video"] = str(dataset.whole_body_path) if dataset.published else None
            result["frames"] = dataset.count if dataset.published else 0
        self.write_json("result.json", result)
        return {**result, "episode_dir": str(self.directory), "turns": self.turns}
