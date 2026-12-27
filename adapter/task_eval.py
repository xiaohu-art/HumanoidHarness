"""Local Full40 scenes and official online task outcomes."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from config import DOJO
from core import CONTROL_HZ, validate_deadline, write
from h05_binding import resolve_task
from outcome_monitor import OutcomeMonitor
from terminal_monitor import EpisodeTerminal

TASKS = {row["task_id"]: row for row in json.loads(DOJO.tasks.read_text())["tasks"]}
MAX_CONTROL_STEPS = validate_deadline(180)


def task_environment(task_id):
    """Apply the same task binding as Dojo's native_worker."""
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_humanoidbench_tasks import configure
    from humanoidbench.env import SceneEnv

    row = TASKS[task_id]
    env = SceneEnv(row["scene"], robot=True, task=row["runtime_task_id"])
    configure(env)
    attach_camera_mounts(env)
    env.task = resolve_task(env.task)
    return env


def local_case(env, task):
    """Identify the actual local reset without claiming a frozen benchmark trial."""
    model = np.empty(mujoco.mj_sizeModel(env.model), dtype=np.uint8)
    mujoco.mj_saveModel(env.model, buffer=model)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(env.model, spec))
    mujoco.mj_getState(env.model, env.data, state, spec)
    if env.scene != task["scene"] or env.task["id"] != task["runtime_task_id"]:
        raise ValueError("Scene or runtime ID does not match the selected task")
    if not np.isfinite(state).all():
        raise ValueError("Nonfinite initial MuJoCo state")
    return {
        "scene": env.scene,
        "model_sha256": sha256(model).hexdigest(),
        "cases": {
            "local": {
                "task": env.task["id"],
                "status": "accepted",
                "sha256": sha256(state).hexdigest(),
            }
        },
    }


class TaskEvaluation:
    """The official online outcome determines both stopping and success."""

    def __init__(self, env, task_id, *, autonomous=False):
        self.task = TASKS[task_id]
        asset = local_case(env, self.task)
        # The monitor requires a directory for its per-step audit files.
        # Only the outcome summary belongs in a collection.
        self.temporary = TemporaryDirectory(prefix="dojo-outcome-")
        root = Path(self.temporary.name)
        identity = dict(
            checkpoint="harness" if autonomous else "adapter",
            task=env.task["id"],
            trial="local",
            max_control_steps=MAX_CONTROL_STEPS,
        )
        write(root / "episode_manifest.json", dict(**identity, control_hz=CONTROL_HZ))
        self.online = OutcomeMonitor(env, root, identity, asset["cases"]["local"], asset)
        if self.online.result["status"] == "INVALID":
            self.finish()

    @property
    def finished(self):
        return self.online.closed

    def capture_step(self):
        try:
            self.online.capture_step()
        except EpisodeTerminal:
            self.finish()
            return
        if self.online.result["simulated_s"] >= self.online.deadline:
            self.finish("deadline")

    def finish(self, reason="manual"):
        if not self.finished:
            try:
                self.online.close(reason)
            finally:
                self.temporary.cleanup()
        return self.summary()

    def summary(self):
        result = self.online.result
        status = result["status"]
        return {
            "task_id": self.task["task_id"],
            "runtime_task_id": self.task["runtime_task_id"],
            "status": status,
            "success": {"SUCCESS": True, "FAILURE": False}.get(status),
            "reasons": result["reasons"],
            "completed_at_s": result["completed_at_s"],
        }
