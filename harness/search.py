"""Staged search with reversible control turns and a single verified publication."""

from contextlib import closing, ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from adapter import HumanoidDojoAdapter
from adapter.checkpoint import Checkpoint
from config import ROLLOUTS
from .collection import publish_branch
from .kinematics.viewer import FKViewer
from .recorder import IMAGE_FIELDS
from .sandbox import sandbox
from .simulation import Simulation
from .tools import RobotTools


class Search:
    """One live scene. Only the current branch owns actions and checkpoints."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.actions = []
        self.trials = []
        self.path = {}
        self.sim = Simulation(adapter, record=self.record)
        self.robot = RobotTools(adapter, simulation=self.sim)

    def close(self):
        self.path.clear()
        self.sim.record = None
        self.robot.close()

    def record(self, adapter):
        self.actions.append(adapter.controller.last_action.astype(np.float32))

    def checkpoint(self):
        return Checkpoint(self.adapter, self.sim.step_count)

    def restore(self, point):
        point.restore()
        self.sim.step_count = point.step
        del self.actions[point.step :]
        self.robot.controller = self.adapter.controller
        self.robot.observation = None
        self.robot.ego_masks.clear()

    def rewind(self, turn):
        """Discard this attempt and all its descendants, keeping the trial log."""
        point = self.path[turn]
        self.restore(point)
        for key in list(self.path):
            if key >= turn:
                del self.path[key]
                self.trials[key]["kept"] = False
        return {"turn": turn, "stage": self.trials[turn]["stage"], "frame": point.step}

    def observe(self, directory, fk, turn, output, error, restored):
        state, frame = self.robot.snapshot()
        frame["fk"] = fk.render(state["joint_positions"])
        views = {}
        for key, field in IMAGE_FIELDS.items():
            path = directory / f"{key}.png"
            Image.fromarray(frame[key]).save(path)
            views[field + "_path"] = path
        checkpoints = [
            {"turn": key, "stage": self.trials[key]["stage"], "frame": point.step}
            for key, point in self.path.items()
        ]
        return dict(
            turn=turn,
            task_id=self.adapter.task_id,
            instruction=self.adapter.instruction,
            state=state,
            frame=frame,
            output=output,
            error=error,
            search=dict(checkpoints=checkpoints, restored=restored),
            **views,
        )

    def run(self, policy, max_turns):
        """Review each action from the next live observation, or retry an earlier one."""
        output, error, restored = "", None, None
        with (
            TemporaryDirectory(prefix="dojo-search-") as directory,
            closing(FKViewer()) as fk,
            ExitStack() as workers,
        ):
            session = None
            for turn in range(max_turns):
                if self.adapter.done:
                    raise RuntimeError(f"Inactive task at search start: {self.adapter.evaluate()}")
                feedback = self.observe(Path(directory), fk, turn, output, error, restored)
                code = policy(feedback)
                stage, rewind = policy.stage, policy.rewind_to
                trial = dict(turn=turn, stage=stage, start=len(self.actions), kept=False)
                if summary := getattr(policy, "action_summary", ""):
                    trial["summary"] = summary
                self.trials.append(trial)
                output, error, restored = "", None, None
                if rewind is not None:
                    if type(rewind) is not int or rewind not in self.path:
                        error = "Choose a turn listed in search.checkpoints."
                    else:
                        restored = self.rewind(rewind)
                elif not isinstance(code, str) or not code.strip():
                    error = "Supply Python code or choose a checkpoint."
                else:
                    if session is None:
                        session = workers.enter_context(sandbox(self.robot))
                    point = self.checkpoint()
                    output, error = session.execute(code)
                    trial["end"] = len(self.actions)
                    if trial["end"] > point.step:
                        self.path[turn] = point
                        trial.update(plan=policy.plan, kept=True)
                        if self.adapter.done:
                            outcome = self.adapter.evaluate()
                            if outcome["status"] == "INVALID":
                                raise RuntimeError(f"Invalid task: {outcome}")
                            if not outcome["success"]:
                                error = "Trial ended without success. Try a different action."
                        if error:
                            restored = self.rewind(turn)
                            output = ""
                if restored is not None:
                    # The conversation retains lessons. Python variables and stale masks
                    # from a discarded future must never act on the restored scene.
                    trial["rewind_to"] = restored["turn"]
                    workers.close()
                    session = None
                if error:
                    trial["error"] = error
                status = f"{self.adapter.task_id} turn {turn} [{stage}] frame {len(self.actions)}"
                if restored is not None:
                    status += f" (rewound to turn {restored['turn']})"
                print(status, error or trial.get("summary", ""), file=sys.stderr, flush=True)
                if self.adapter.done and self.adapter.evaluate()["success"] is True:
                    return True
        return False

    def stages(self):
        return [
            (point.step, self.trials[key]["stage"], self.trials[key]["plan"])
            for key, point in self.path.items()
        ]


def collect(task, policy, *, max_turns=50, rollouts_dir=ROLLOUTS):
    """Release the search simulator and ARDY before opening the recording scene."""
    with HumanoidDojoAdapter(task=task) as adapter:
        adapter.reset(autonomous=True)
        with closing(Search(adapter)) as search:
            if not search.run(policy, max_turns):
                return dict(
                    task=task,
                    success=False,
                    stop_reason="turn_limit",
                    trials=len(search.trials),
                    episode_dir=None,
                )
            stages = search.stages()
            actions, trials = search.actions, search.trials
            outcome = adapter.finish()
    return publish_branch(
        task, actions, stages, trials, outcome=outcome, policy=policy, rollouts_dir=rollouts_dir
    )
