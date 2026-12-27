"""H06 search from a former Codex run, with host-side checks on the simulated bear.

Run from humanoid-harness with
MUJOCO_GL=egl ../SONIC/envs/eval-sim/bin/python -B -m experiments.h06
"""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from adapter import HumanoidDojoAdapter
from adapter.trajectory import HZ
from harness.collection import publish_branch
from harness.search import Search


def candidates(stage, moves):
    if stage == "lift":
        # Search from a gentle grip to the original finger closure.
        for strength in (0.75, 0.90, 1.0):
            trial = deepcopy(moves)
            before, after = [np.asarray(m["fingers"]["right"]) for m in moves[1:3]]
            if strength < 1:
                trial[2]["fingers"]["right"] = (before + strength * (after - before)).tolist()
            yield {"closure": strength}, trial
    elif stage == "carry":
        # Shorten the final walking segment if the bear can still clear the edge.
        for trim in (0.48, 0.24, 0.0):
            trial = deepcopy(moves)
            trial[-2]["duration"] = round(trial[-2]["duration"] - trim, 2)
            yield {"trim_s": trim}, trial
    else:
        yield {}, moves


def assess(a, stage, bed_z):
    """Use geometry to prune attempts. Only the online monitor can accept a release."""
    data = a.env.data
    bear = data.body("H_doll_bed").xpos
    wrist = data.body("g1_right_wrist_yaw_link").xpos
    top = data.geom("right_desk_top_collision")
    local = top.xmat.reshape(3, 3).T @ (bear - top.xpos)
    size = a.env.model.geom(top.id).size
    margin = np.min(size[:2] - np.abs(local[:2]))
    lift = bear[2] - bed_z
    gap = np.linalg.norm(bear - wrist)
    metrics = dict(
        lift_m=round(float(lift), 4),
        wrist_gap_m=round(float(gap), 4),
        desk_margin_m=round(float(margin), 4),
    )
    if stage == "approach":
        passed = gap < 0.22
    elif stage == "lift":
        passed = lift > 0.04 and gap < 0.18
    elif stage == "carry":
        passed = gap < 0.18 and margin > 0.04 and local[2] > size[2]
    else:
        passed = a.evaluate()["success"] is True
    return bool(passed), metrics


def search():
    """Backtrack to the preceding stage when a stage runs out of candidates."""
    stages = json.loads(Path(__file__).with_name("h06_moves.json").read_text())
    trials = []
    with HumanoidDojoAdapter(task="H06") as a:
        a.reset(autonomous=True)
        bed_z = a.env.data.body("H_doll_bed").xpos[2]
        with closing(Search(a)) as branch:

            def visit(index):
                if index == len(stages):
                    return {}
                stage = list(stages)[index]
                checkpoint = branch.checkpoint()
                for n, (params, moves) in enumerate(candidates(stage, stages[stage])):
                    if n:
                        branch.restore(checkpoint)
                    for move in moves:
                        branch.robot.move(**move)
                        if a.done:
                            break
                    passed, metrics = assess(a, stage, bed_z)
                    trial = dict(
                        stage=stage,
                        **params,
                        start=checkpoint.step,
                        end=len(branch.actions),
                        restored=bool(n),
                        **metrics,
                        passed=passed,
                    )
                    trials.append(trial)
                    print(trial, flush=True)
                    if passed and (not a.done or index + 1 == len(stages)):
                        tail = visit(index + 1)
                        if tail is not None:
                            return {stage: moves, **tail}
                return None

            selected = visit(0)
            if selected is None or a.finish()["success"] is not True:
                raise RuntimeError("No successful H06 branch")
            return branch.actions, labels(selected), trials, a.evaluate()


def labels(selected):
    stages = []
    frame = 0
    for stage, moves, plan in [
        (
            "reach",
            selected["approach"],
            "Step closer to the bed and bend both knees to reach beside the teddy.",
        ),
        ("grip", selected["lift"], "Close the right hand around the teddy and lift it as I stand."),
        (
            "carry",
            selected["carry"],
            "Turn toward the bedside desk and carry the teddy over the tabletop.",
        ),
        ("place", selected["release"][:3], "Lower the teddy onto the desk and open my right hand."),
        (
            "settle",
            selected["release"][3:],
            "Draw my right hand back so the teddy can settle freely.",
        ),
    ]:
        stages.append((frame, stage, plan))
        frame += sum(round(m.get("duration", 1) * HZ) for m in moves)
    return stages


if __name__ == "__main__":
    actions, stages, trials, outcome = search()
    result = publish_branch("H06", actions, stages, trials, outcome=outcome)
    print(result["episode_dir"])
