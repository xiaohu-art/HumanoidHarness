"""G1 SONIC control at 50 Hz using the official Full40 CPU backend."""

import numpy as np
import onnxruntime as ort

from config import SONIC
from .trajectory import Move, PAIRS, Trajectory, smooth
from g1_humanoidbench_bridge import BODY_NAMES, DEFAULT_Q, HAND_NAMES, SonicAdapter

from sonic_policy_backend import SonicMotionEncoder, SonicPolicyBackend

# H01 observation.state uses index, middle, thumb. Its recorded actions use
# DDS thumb, index, middle despite the action labels in the v1.0 metadata.
STATE_NAMES = BODY_NAMES + sorted(HAND_NAMES)
STATE_INDEX = np.array([(BODY_NAMES + HAND_NAMES).index(n) for n in STATE_NAMES])


def finite_vector(values, size, label):
    v = np.asarray(values, dtype=np.float64)
    if (
        v.shape != (size,)
        or not np.isfinite(v).all()
        or np.any(np.abs(v) > np.finfo(np.float32).max)
    ):
        raise ValueError(f"Expected {size} finite values for {label}")
    return v


def heading_quat(heading):
    """Yaw in the planner's spawn frame, in MuJoCo wxyz order."""
    half = heading / 2
    return [np.cos(half), 0.0, 0.0, np.sin(half)]


class MotionPlanner:
    """Plan in the spawn heading frame. Keep the previous four-frame context."""

    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(SONIC.velocity_planner),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {
            i.name: np.zeros(i.shape, np.int64 if i.type == "tensor(int64)" else np.float32)
            for i in self.session.get_inputs()
        }
        self.inputs["allowed_pred_num_tokens"][0, :6] = 1
        self.inputs["height"][:] = -1
        self.reset()

    def reset(self, heading=0.0):
        self.plan = None
        self.tick = 0
        self.heading = heading
        self.previous = None

    def replan(self, velocity, initial):
        x = self.inputs
        if self.plan is None:
            x["context_mujoco_qpos"][:] = initial
        else:
            start = min(round(self.tick * 30 / 50), len(self.plan) - 4)
            x["context_mujoco_qpos"][0] = self.plan[start : start + 4]
        vx, vy, omega = velocity
        speed = np.hypot(vx, vy)
        facing = self.heading + omega * 0.75
        direction = self.heading + np.arctan2(vy, vx)
        x["mode"][:] = 0 if speed == 0 else (1 if speed < 0.8 else 2)
        x["target_vel"][:] = speed
        x["movement_direction"][0] = [np.cos(direction), np.sin(direction), 0.0] if speed else 0.0
        x["facing_direction"][0] = [np.cos(facing), np.sin(facing), 0.0]
        poses, length = self.session.run(["mujoco_qpos", "num_pred_frames"], x)
        plan = poses[0, : int(length[0])].astype(np.float64)
        if len(plan) < 6 or not np.isfinite(plan).all():
            raise RuntimeError("Invalid SONIC motion plan")
        self.plan, self.tick, self.previous = plan, 0, velocity.copy()

    def reference(self, velocity, initial=None):
        # Velocity needs a new plan after 15 control ticks (9 planner frames).
        if (
            self.plan is None
            or not np.array_equal(self.previous, velocity)
            or self.tick >= 15
            or round(self.tick * 0.6) + 4 >= len(self.plan)
        ):
            self.replan(velocity, initial)
        # Resample 30 Hz qpos at 50 Hz. Use the short arc for quaternion pairs.
        times = np.minimum((self.tick + PAIRS) * 0.6, len(self.plan) - 1)
        i = times.astype(int)
        a, b = self.plan[i], self.plan[np.minimum(i + 1, len(self.plan) - 1)]
        flip = (a[..., 3:7] * b[..., 3:7]).sum(axis=-1) < 0
        b[flip, 3:7] *= -1
        samples = a + (times - i)[..., None] * (b - a)
        quat = samples[:, 0, 3:7]
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        self.tick += 1
        self.heading += velocity[2] / 50
        return samples[:, :, 7:], quat


class SonicController:
    """Encode motion references or consume one recorded Action78 per tick."""

    def __init__(self, env):
        self.env = env
        if not np.isclose(env.model.opt.timestep, 0.002, rtol=0, atol=1e-12):
            raise ValueError("SONIC requires a 2 ms MuJoCo step")
        self.bridge = SonicAdapter(env, SONIC.root)
        self.pelvis = self.bridge.pelvis
        self.encoder = SonicMotionEncoder(SONIC.root)
        self.decoder = SonicPolicyBackend(env.model, env.data, self.bridge, SONIC.root)
        self.planner = None  # Latent replay and standing do not load the 774 MB planner.
        self.limits = env.model.jnt_range[self.bridge.joints]
        self.indices = {"g1_" + name: i for i, name in enumerate(self.bridge.names)}
        self.mode = "Balance"

    @property
    def root_quat(self):
        start = self.bridge.rootqa + 3
        return self.env.data.qpos[start : start + 4]

    def reset(self):
        self.bridge.initialize()
        self.bridge.last_command = None
        self.decoder.history.clear()
        self.decoder.last_action.fill(0)
        self.decoder.previous_time = None
        self.decoder.policy_ticks = 0
        self.current = self.env.data.qpos[self.bridge.qa].copy()
        self.rate = np.zeros(29)
        self.orientation = np.array(heading_quat(0))
        self.controlled = np.zeros(29, bool)
        self.trajectory = None
        self.brake = 0
        self.mode = "Balance"
        self.last_action = self.diagnostics = None
        if self.planner:
            self.planner.reset()
        self.encoder.reset_heading(self.root_quat, [1.0, 0.0, 0.0, 0.0])

    def state46(self):
        """H01 observation order, radians followed by projected unit gravity."""
        data = self.env.data
        gravity = -data.xmat[self.pelvis].reshape(3, 3)[2]
        return np.r_[data.qpos[self.bridge.qa[STATE_INDEX]], gravity]

    def start_move(self, move):
        """The next control tick owns the handoff, including consecutive walks."""
        if move.clip is not None:
            # ARDY predictions are local to the pelvis at the history endpoint.
            self.encoder.reset_heading(self.root_quat, heading_quat(0))
            self.brake = 0
            if self.planner:
                self.planner.reset()
        elif move.velocity is not None:
            if self.planner is None:
                self.planner = MotionPlanner()
            if self.planner.plan is None:
                w, x, y, z = self.orientation
                self.planner.heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self.brake = 0
        elif self.planner and self.planner.plan is not None and not self.brake:
            self.brake = 1
        self.trajectory = Trajectory(move, self.current, self.rate, self.controlled)
        if move.clip is not None or move.velocity is not None:
            self.controlled = self.trajectory.controlled
        else:
            self.controlled = self.controlled | self.trajectory.controlled

    def body_window(self, track):
        move = track.move
        if move.clip is not None:
            self.mode = "ARDY"
            idx = np.minimum(track.tick + PAIRS, move.steps - 1)
            return move.clip.q[idx], move.clip.quat[idx[:, 0]]
        if move.velocity is not None:
            self.mode = "Walk"
            initial = None
            if self.planner.plan is None:
                height = self.env.data.qpos[self.bridge.rootqa + 2]
                initial = np.r_[0.0, 0.0, height, self.orientation, self.current[:29]]
            return self.planner.reference(move.velocity, initial)

        self.mode = "Balance"
        if self.brake:
            # Finish a step only when time actually advances without another walk.
            q, quat = self.planner.reference(np.zeros(3))
            w = smooth((self.brake + PAIRS) / 30)
            q += w[..., None] * (DEFAULT_Q - q)
            q[..., self.controlled] = track.start[:29][self.controlled]
            end = np.asarray(heading_quat(self.planner.heading))
            quat[quat @ end < 0] *= -1
            quat += w[:, :1] * (end - quat)
            quat /= np.linalg.norm(quat, axis=1, keepdims=True)
            self.brake += 1
            if self.brake > 30:
                self.planner.reset(self.planner.heading)
                self.brake = 0
            return q, quat
        return np.tile(self.current[:29], (*PAIRS.shape, 1)), np.tile(
            self.orientation, (len(PAIRS), 1)
        )

    def reference_action(self):
        track = self.trajectory
        if track is None or track.tick >= track.move.steps:
            # Evaluation keeps running while the policy thinks. Never keep walking.
            self.start_move(Move(steps=1))
            track = self.trajectory
        samples, quat = self.body_window(track)
        q, dq, fingers = track.sample(samples)
        self.current[:29], self.current[29:] = q[0], fingers
        self.rate = dq[0].copy()
        self.orientation = quat[0].copy()
        token, _ = self.encoder.encode_g1(q, dq, quat, self.root_quat, joint_order="mujoco")
        return np.r_[token, fingers]

    def command(self, action78=None):
        if action78 is None:
            action = self.reference_action()
        else:
            action = finite_vector(action78, 78, "Action78")
            self.mode = "Replay"
        command, self.diagnostics = self.decoder.step(action[:64], action[64:])
        self.last_action = action.copy()
        return command

    def physics_step(self, command):
        self.bridge.apply_command(command)
        self.env.step()
        # Match collect_trial's outcome mode. The online monitor controls termination.
        data = self.env.data
        if not all(np.isfinite(v).all() for v in (data.qpos, data.qvel, data.ctrl)):
            raise RuntimeError("Nonfinite MuJoCo state")

    def close(self):
        self.encoder.close()
        self.decoder.close()
        self.planner = None
