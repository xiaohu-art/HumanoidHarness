"""H06 search from a former Codex run, with host-side checks on the simulated bear.

Run from humanoid-harness with
MUJOCO_GL=egl ../SONIC/envs/eval-sim/bin/python -B -m experiments.h06
"""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path

import mujoco
import numpy as np

from adapter import HumanoidDojoAdapter
from harness.simulation import Simulation
from harness.tools import RobotTools


class Tape(list):
    def record(self, adapter):
        self.append(adapter.controller.last_action.copy())


class Checkpoint:
    """An H06 move boundary. The scene is static apart from MuJoCo state."""

    def __init__(self, sim):
        a = sim.adapter
        env, c, monitor = a.env, a.controller, a.evaluation.online
        self.step = sim.step_count
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(env.model, self.spec))
        mujoco.mj_getState(env.model, env.data, self.state, self.spec)
        # The monitor's audit stream is temporary and write-only. Restore its
        # state machines, then require two fresh linear runs for publication.
        shared = [
            env,
            env.model,
            env.data,
            c.encoder.session,
            c.decoder.session,
            monitor.stream,
            monitor.writer,
        ]
        if c.planner:
            shared.append(c.planner.session)
        self.shared = {id(x): x for x in shared}
        self.saved = deepcopy((a.history, c, monitor), self.shared.copy())

    def restore(self, sim, robot):
        a = sim.adapter
        if a.done:
            raise RuntimeError("Cannot rewind a closed task monitor")
        env = a.env
        mujoco.mj_setState(env.model, env.data, self.state, self.spec)
        mujoco.mj_forward(env.model, env.data)
        # Forward dynamics changes the warm start for the constraint solver.
        mujoco.mj_setState(env.model, env.data, self.state, self.spec)
        a.history, a.controller, a.evaluation.online = deepcopy(self.saved, self.shared.copy())
        robot.controller = a.controller
        a.cached_frame = robot.observation = None
        sim.step_count = self.step
        del sim.dataset[self.step :]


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
    tape, trials = Tape(), []
    with HumanoidDojoAdapter(task="H06") as a:
        a.reset(autonomous=True)
        bed_z = a.env.data.body("H_doll_bed").xpos[2]
        sim = Simulation(a, dataset=tape)
        with sim, closing(RobotTools(a, simulation=sim)) as robot:

            def visit(index):
                if index == len(stages):
                    return {}
                stage = list(stages)[index]
                checkpoint = Checkpoint(sim)
                for n, (params, moves) in enumerate(candidates(stage, stages[stage])):
                    if n:
                        checkpoint.restore(sim, robot)
                    for move in moves:
                        robot.move(**move)
                        if a.done:
                            break
                    passed, metrics = assess(a, stage, bed_z)
                    trial = dict(
                        stage=stage,
                        **params,
                        start=checkpoint.step,
                        end=sim.step_count,
                        restored=bool(n),
                        **metrics,
                        passed=passed,
                    )
                    trials.append(trial)
                    print(trial, flush=True)
                    if passed:
                        tail = visit(index + 1)
                        if tail is not None:
                            return {stage: moves, **tail}
                    if a.done:
                        raise RuntimeError(f"Search stopped at {stage}: {a.evaluate()}")
                return None

            selected = visit(0)
            if selected is None or a.finish()["success"] is not True:
                raise RuntimeError("No successful H06 branch")
    return selected, np.asarray(tape, dtype=np.float32), trials


class SelectedMoves:
    """Only the selected moves go through normal collection, from the original reset."""

    model = "H06 scripted search from prior Codex moves"
    plans = {
        "reach": "Step closer to the bed and bend both knees to reach beside the teddy.",
        "grip": "Close the right hand around the teddy and lift it as I stand.",
        "carry": "Turn toward the bedside desk and carry the teddy over the tabletop.",
        "place": "Lower the teddy onto the desk and open my right hand.",
        "settle": "Draw my right hand back so the teddy can settle freely.",
    }

    def __init__(self, selected):
        self.steps = [
            ("reach", selected["approach"]),
            ("grip", selected["lift"]),
            ("carry", selected["carry"]),
            ("place", selected["release"][:3]),
            ("settle", selected["release"][3:]),
        ]

    def __call__(self, feedback):
        if feedback["error"]:
            raise RuntimeError(feedback["error"])
        self.stage, moves = self.steps[feedback["turn"]]
        self.plan = self.plans[self.stage]
        return "\n".join(f"robot.move(**{m!r})" for m in moves)


def collect(selected, tape, trials):
    from tempfile import TemporaryDirectory

    from config import ROLLOUTS
    from harness import Runner
    from harness.recorder import new_episode_directory
    from harness.replay import read_episode, replay

    policy = SelectedMoves(selected)
    with TemporaryDirectory(dir=ROLLOUTS.parent, prefix=".h06-") as root:
        with HumanoidDojoAdapter(task="H06") as a:
            result = Runner(a, rollouts_dir=root).run(
                policy, mode="collection", rgbd=True, max_turns=len(policy.steps)
            )
        if not result["success"] or any(turn["error"] for turn in result["turns"]):
            raise RuntimeError(f"Collection did not reproduce the search: {result['outcome']}")
        _, _, actions = read_episode(result["dataset"], check_videos=False)
        if not np.array_equal(actions, tape):
            raise RuntimeError("Collected actions differ from the selected branch")
        validation = replay(result["dataset"])
        if validation["outcome"]["success"] is not True:
            raise RuntimeError(f"Replay failed: {validation}")
        print(validation, flush=True)

        source = Path(result["episode_dir"])
        target = new_episode_directory(ROLLOUTS / "H06")
        try:
            for name in ("result.json", "metadata.json"):
                path = source / name
                data = json.loads(path.read_text())
                if name == "metadata.json":
                    data["episode"] = target.name
                else:
                    for field in ("dataset", "whole_body_video"):
                        data[field] = str(target / Path(data[field]).name)
                path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            report = {"trials": trials, "replay": validation}
            (source / "search.json").write_text(json.dumps(report, indent=2) + "\n")
            source.replace(target)
        except BaseException:
            target.rmdir()
            raise
        print(target)


if __name__ == "__main__":
    collect(*search())
