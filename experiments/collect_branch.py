"""Collect the winning 50 Hz branch in a fresh scene and verify a second replay."""

from contextlib import closing
from copy import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from adapter import HumanoidDojoAdapter
from config import ROLLOUTS
from harness.dataset import EpisodeWriter
from harness.kinematics.viewer import FKViewer
from harness.recorder import Recorder, new_episode_directory
from harness.replay import replay


class Branch:
    model = "Staged search over SONIC actions"


def collect(task, actions, stages, trials):
    """Stages are (first frame, stage name, plan) triples on the winning branch."""
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 78 or not np.isfinite(actions).all():
        raise ValueError("Invalid SONIC actions")
    starts = [s[0] for s in stages] + [len(actions)]
    if starts[0] != 0 or np.any(np.diff(starts) <= 0):
        raise ValueError("Invalid stage boundaries")
    with TemporaryDirectory(dir=ROLLOUTS.parent, prefix=".branch-") as root:
        rec = Recorder(root)
        with HumanoidDojoAdapter(task=task) as a, closing(FKViewer()) as fk:
            a.reset(autonomous=True)
            rec.start_episode(a, Branch(), mode="collection")
            rec.metadata["action_runtime"] = "SONIC Action78 replay"
            with EpisodeWriter(rec.directory / "dataset", a) as writer:
                for i, (start, stage, plan) in enumerate(stages):
                    print(stage, start, flush=True)
                    state = a.observe()
                    frame = a.camera.render(copy(a.env.data))
                    frame["fk"] = fk.render(state["joint_positions"])
                    rec.record_observation(
                        dict(turn=i, instruction=a.instruction, state=state, frame=frame)
                    )
                    rec.record_session(None, stage)
                    # Keep source code supervision empty for a numeric action stream.
                    writer.begin_turn(i + 1, plan, "")
                    code = f"for action in actions[{start}:{starts[i + 1]}]:\n    adapter.step_control(action)"
                    rec.record_action(code, content=plan, plan=plan)
                    for action in actions[start : starts[i + 1]]:
                        if a.done:
                            if i == len(stages) - 1 and a.evaluate()["success"] is True:
                                break
                            raise RuntimeError(f"Unexpected stop at {writer.count}: {a.evaluate()}")
                        a.step_control(action, record=writer.record)
                    rec.record_execution(code, "", None, state["sim_time"], float(a.env.data.time))
            outcome = a.finish()
            if not writer.published or outcome["success"] is not True:
                raise RuntimeError(f"Collection failed: {outcome}")
            rec.finish_episode("environment_done", a.observe(), outcome, dataset=writer)
        validation = replay(writer.root)
        if validation["outcome"] != outcome or validation["frames"] != writer.count:
            raise RuntimeError(f"Replay differs from collection: {validation}")
        print(validation, flush=True)
        rec.write_json("search.json", dict(trials=trials, replay=validation))
        target = new_episode_directory(ROLLOUTS / task)
        try:
            rec.write_json("metadata.json", dict(rec.metadata, episode=target.name))
            result = json.loads((rec.directory / "result.json").read_text())
            for key in ("dataset", "whole_body_video"):
                result[key] = str(target / Path(result[key]).name)
            rec.write_json("result.json", result)
            rec.directory.replace(target)
        except BaseException:
            target.rmdir()
            raise
        print(target, flush=True)
