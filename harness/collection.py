"""Record the selected 50 Hz branch in a fresh scene, then verify a separate replay."""

from contextlib import closing
from copy import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from adapter import HumanoidDojoAdapter
from config import ROLLOUTS
from .dataset import EpisodeWriter
from .kinematics.viewer import FKViewer
from .recorder import Recorder, new_episode_directory
from .replay import replay


def publish_branch(task, actions, stages, trials, *, outcome, policy=None, rollouts_dir=ROLLOUTS):
    """Stages are (first frame, stage name, plan) on the winning branch only."""
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 78 or not np.isfinite(actions).all():
        raise ValueError("Invalid SONIC actions")
    if outcome["task_id"] != task or outcome["success"] is not True:
        raise ValueError("Search did not reach online success for this task")
    starts = [s[0] for s in stages] + [len(actions)]
    if not stages or starts[0] != 0 or np.any(np.diff(starts) <= 0):
        raise ValueError("Invalid stage boundaries")
    root = Path(rollouts_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".branch-") as temp:
        print(f"{task} recording {len(actions)} frames", file=sys.stderr, flush=True)
        rec = Recorder(temp)
        with HumanoidDojoAdapter(task=task) as a, closing(FKViewer()) as fk:
            a.reset(autonomous=True)
            rec.start_episode(a, policy, mode="collection")
            rec.metadata["action_runtime"] = "SONIC Action78 replay"
            rec.metadata["strategy"] = "staged_search"
            with EpisodeWriter(rec.directory / "dataset", a) as writer:
                for i, (start, stage, plan) in enumerate(stages):
                    state = a.observe()
                    frame = a.camera.render(copy(a.env.data))
                    frame["fk"] = fk.render(state["joint_positions"])
                    rec.record_observation(
                        dict(turn=i, instruction=a.instruction, state=state, frame=frame)
                    )
                    rec.record_session(getattr(policy, "thread_id", None), stage)
                    # These are recorded actions. Do not infer Python supervision from them.
                    writer.begin_turn(i + 1, plan, "")
                    code = f"for action in actions[{start}:{starts[i + 1]}]:\n    adapter.step_control(action)"
                    rec.record_action(code, content=plan or "", plan=plan)
                    for action in actions[start : starts[i + 1]]:
                        if a.done:
                            raise RuntimeError(
                                f"Early stop at frame {writer.count}: {a.evaluate()}"
                            )
                        a.step_control(action, record=writer.record)
                    rec.record_execution(code, "", None, state["sim_time"], float(a.env.data.time))
            actual = a.finish()
            if not writer.published or actual != outcome or writer.count != len(actions):
                raise RuntimeError(f"Recording differs from search: {actual}")
            result = rec.finish_episode("environment_done", a.observe(), actual, dataset=writer)
        print(f"{task} verifying independent replay", file=sys.stderr, flush=True)
        validation = replay(writer.root, expected_actions=actions)
        if validation["outcome"] != outcome or validation["frames"] != len(actions):
            raise RuntimeError(f"Replay differs from collection: {validation}")
        rec.write_json("search.json", dict(trials=trials, replay=validation))
        target = new_episode_directory(root / task)
        try:
            rec.write_json("metadata.json", dict(rec.metadata, episode=target.name))
            result.pop("turns")
            result["episode_dir"] = str(target)
            for key in ("dataset", "whole_body_video"):
                result[key] = str(target / Path(result[key]).name)
            rec.write_json("result.json", result)
            rec.directory.replace(target)
        except BaseException:
            target.rmdir()
            raise
        return result
