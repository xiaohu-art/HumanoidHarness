"""Run one policy episode with generated Python isolated from the simulator."""

from collections.abc import Callable
from contextlib import closing, nullcontext
from traceback import format_exception_only

from config import ROLLOUTS
from .kinematics.viewer import FKViewer
from .recorder import Recorder
from .sandbox import sandbox
from .simulation import Simulation
from .tools import RobotTools


class Runner:
    """Drive a policy with robot observations and feedback from its last action."""

    def __init__(self, adapter, *, rollouts_dir=ROLLOUTS):
        self.adapter = adapter
        self.recorder = Recorder(rollouts_dir)

    def run(
        self,
        policy: Callable[[dict], str],
        *,
        max_turns: int = 50,
        rgbd: bool = False,
        viser: bool = False,
        mode: str = "evaluation",
    ) -> dict:
        """Run Python actions until the environment ends or the turn budget runs out."""
        if mode not in ("evaluation", "collection"):
            raise ValueError(f"Unknown run mode: {mode}")
        if hasattr(policy, "set_run_mode"):
            policy.set_run_mode(mode)
        self.recorder.start_episode(self.adapter, policy, mode=mode)
        dataset = None
        reason, error = "error", None
        try:
            self.adapter.reset(autonomous=True)
            if mode == "collection":
                from .dataset import EpisodeWriter

                dataset = EpisodeWriter(
                    self.recorder.directory / "dataset", self.adapter
                )
            simulation = Simulation(self.adapter, dataset=dataset)
            robot = RobotTools(self.adapter, simulation=simulation)
            display = nullcontext()
            if viser:
                from .viser_viewer import live_view

                display = live_view(simulation)
            with (
                dataset if dataset is not None else nullcontext(),
                closing(robot),
                closing(FKViewer()) if rgbd else nullcontext() as fk,
                sandbox(robot) as session,
                display as viewer,
                simulation,
            ):
                reason = self.policy_loop(policy, robot, session, max_turns, fk, viewer)
        except BaseException as exc:
            reason = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
            error = "".join(format_exception_only(exc)).strip()
            raise
        finally:
            outcome = self.adapter.finish("system_error" if reason == "error" else "manual")
            result = self.recorder.finish_episode(
                reason, self.adapter.observe(), outcome, error, dataset=dataset
            )
        return result

    def policy_loop(self, policy, robot, session, max_turns, fk, viewer):
        simulation = robot.simulation
        output, error = "", None
        for turn in range(max_turns):
            if simulation.done:
                return "environment_done"
            state, frame = robot.snapshot(fk is not None)
            if fk is not None:
                frame["fk"] = fk.render(state["joint_positions"])
                if viewer is not None:
                    viewer.observation = (state, frame)
            feedback = {
                "turn": turn,
                "task_id": self.adapter.task_id,
                "instruction": self.adapter.instruction,
                "state": state,
                "frame": frame,
                "output": output,
                "error": error,
            }
            feedback.update(self.recorder.record_observation(feedback))
            try:
                code = policy(feedback)
            finally:
                self.recorder.record_session(
                    getattr(policy, "thread_id", None), getattr(policy, "stage", None)
                )
            # The task may have ended while the policy was deciding.
            done = simulation.done
            has_code = isinstance(code, str) and bool(code.strip())
            plan = getattr(policy, "plan", None) if has_code else None
            self.recorder.record_action(
                code,
                content=getattr(policy, "action_summary", ""),
                plan=plan,
                discarded=done or not has_code,
            )
            if done:
                return "environment_done"
            if not has_code:
                output = ""
                error = "The episode is still active. Supply nonempty Python code."
                continue

            if simulation.dataset is not None:
                simulation.dataset.begin_turn(turn + 1, plan, code)
            start = simulation.observe()["sim_time"]
            output, error = session.execute(code)
            end = simulation.observe()["sim_time"]
            self.recorder.record_execution(code, output, error, start, end)
        return "environment_done" if simulation.done else "turn_limit"
