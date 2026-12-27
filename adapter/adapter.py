"""HumanoidDojo simulation, SONIC control, observations, and task evaluation."""

from collections import deque

import mujoco
import numpy as np

from humanoidbench.env import SceneEnv
from .rendering import RobotCameras, Viewer
from .task_eval import TASKS, TaskEvaluation, task_environment
from .sonic import SonicController


class HumanoidDojoAdapter:
    """Load the scene and controller. Call reset() to set G1's standing pose."""

    control_period = 0.02

    def __init__(
        self, scene: str = "reference_apartment", *, task: str | None = None, viewer: bool = False
    ):
        self.task_id = task
        self.instruction = TASKS[task]["runtime_prompt"] if task else None
        self.env = task_environment(task) if task else SceneEnv(scene, robot=True)
        self.controller = SonicController(self.env)
        self.history = deque(maxlen=392)  # 196 ARDY frames at half the control rate
        self.physics_steps_per_control = round(self.control_period / self.env.model.opt.timestep)
        self.show_viewer = viewer
        self.viewer = None
        self.cached_frame = None
        self.evaluation = None

        model = self.env.model
        # Full40's first-person camera needs to see hands close to the lens.
        model.vis.map.znear = 0.01 / model.stat.extent
        model.vis.map.zfar = 1000.0 / model.stat.extent
        # Sample depth at pixel centres instead of an off-centre MSAA sample.
        model.vis.quality.offsamples = 0
        self.camera = RobotCameras(self.env)

        # Both arrays include scene objects. G1 joints have separate qpos and qvel indices.
        self.joint_indices = []
        for joint_id in self.controller.bridge.joints:
            name = model.joint(int(joint_id)).name
            if name.startswith("g1_"):
                self.joint_indices.append(
                    (name, model.jnt_qposadr[joint_id], model.jnt_dofadr[joint_id])
                )

    def reset(self, *, initialize=None, autonomous=False) -> dict:
        """Reset the scene and apply any initial pose before the online monitor starts."""
        if self.evaluation:
            self.finish()
            self.evaluation = None
        self.cached_frame = None
        self.env.reset()
        self.controller.reset()
        if initialize is not None:
            initialize(self)
        mujoco.mj_forward(self.env.model, self.env.data)
        self.history.clear()
        self.record_pose()
        if self.task_id:
            self.evaluation = TaskEvaluation(self.env, self.task_id, autonomous=autonomous)
        if self.show_viewer:
            if self.viewer is None or not self.viewer.handle.is_running():
                self.viewer = Viewer(self.env)
            self.viewer.sync(self.env.data.time, self.controller.mode)
        return self.observe()

    @property
    def viewer_closed(self):
        return self.viewer is not None and not self.viewer.handle.is_running()

    @property
    def done(self) -> bool:
        """A finished task or a closed viewer stops the current action."""
        return self.viewer_closed or (self.evaluation is not None and self.evaluation.finished)

    def step_control(self, action78=None, *, record=None, verify_recording=False) -> bool:
        """Refresh the viewer and run one SONIC cycle without sleeping. Skip physics on pause."""
        if self.viewer and self.viewer.paused:
            self.viewer.sync(self.env.data.time, self.controller.mode)
            return False

        self.cached_frame = None
        # The passive viewer exchanges physics data at sync(), outside SONIC inference.
        command = self.controller.command(action78)
        if record is not None:
            # Pair the decoded action with the state that produced it, before physics.
            record(self)
        for _ in range(self.physics_steps_per_control):
            self.controller.physics_step(command)
            if self.evaluation and not self.evaluation.finished:
                self.evaluation.capture_step()
                if self.evaluation.finished and not verify_recording:
                    break
        mujoco.mj_forward(self.env.model, self.env.data)
        self.record_pose()
        if self.viewer:
            self.viewer.sync(self.env.data.time, self.controller.mode)
        return True

    def step(self, steps: int = 1) -> dict:
        """Advance by the requested number of 20 ms SONIC cycles."""
        while steps > 0 and not self.done:
            if self.step_control():
                steps -= 1
            if self.viewer:
                self.viewer.wait(self.control_period)
        return self.observe()

    def step_action78(self, action, *, verify_recording=False) -> dict:
        """Decode a motion token and DDS-ordered Dex3 radians once at 50 Hz."""
        # Old recordings can outlast the online stop point. Keep checking
        # their subsequent states without submitting any more evidence.
        while not self.viewer_closed and (verify_recording or not self.done):
            advanced = self.step_control(action, verify_recording=verify_recording)
            if self.viewer:
                self.viewer.wait(self.control_period)
            if advanced:
                break
        return self.observe()

    def record_pose(self):
        bridge = self.controller.bridge
        q = self.env.data.qpos
        self.history.append(
            np.concatenate((q[bridge.rootqa : bridge.rootqa + 7], q[bridge.qa[:29]]))
        )

    def motion_history(self):
        """Decimate from the newest pose so odd-length moves also end on the current state."""
        return np.asarray(self.history)[::-2][::-1]

    def execute_move(self, move):
        if not self.done:
            self.controller.start_move(move)
        return self.step(move.steps)

    def render(self) -> dict:
        """Capture once per state and return independent copies of all camera arrays."""
        if self.cached_frame is None:
            self.cached_frame = self.camera.render(self.env.data)
        return {name: image.copy() for name, image in self.cached_frame.items()}

    def evaluate(self):
        """Return the online outcome for a task, or None in a free scene."""
        return self.evaluation.summary() if self.evaluation else None

    def finish(self, reason="manual"):
        """Finalize the online task outcome. Call reset() to start another episode."""
        return self.evaluation.finish(reason) if self.evaluation else None

    def observe(self) -> dict:
        data = self.env.data
        gyro = data.sensor("g1_imu-pelvis-angular-velocity").data
        accel = data.sensor("g1_imu-pelvis-linear-acceleration").data
        rotation = data.xmat[self.controller.pelvis].reshape(3, 3)
        return {
            "sim_time": float(data.time),
            "mode": self.controller.mode,
            "base_angular_velocity": gyro.tolist(),
            "imu_acceleration": accel.tolist(),
            "projected_gravity": (rotation.T @ [0.0, 0.0, -1.0]).tolist(),
            "joint_positions": {name: float(data.qpos[q]) for name, q, _ in self.joint_indices},
            "joint_velocities": {name: float(data.qvel[v]) for name, _, v in self.joint_indices},
        }

    def close(self) -> None:
        """Release the scene and controller."""
        if self.viewer:
            self.viewer.close()
            self.viewer = None
        self.finish()
        self.camera.close()
        self.camera = None
        self.cached_frame = None
        self.evaluation = None
        self.controller.close()
        self.env.close()
        self.controller = None
        self.env = None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()
