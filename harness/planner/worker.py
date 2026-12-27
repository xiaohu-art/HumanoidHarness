"""Local ARDY inference in its own Python environment. Stdin/stdout carry JSON lines."""

import json
import sys
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from config import ARDY
from constraints import BASIS, Constraints


def encode_history(qpos, rig, model):
    """Convert measured G1 poses in the move's ground frame into ARDY features."""
    import torch

    # At reset there is just one observation. Pad only the history, never the action.
    pad = max(0, model.num_frames_per_token - len(qpos))
    qpos = np.pad(qpos, ((pad, 0), (0, 0)), mode="edge")
    skeleton = model.motion_rep.skeleton
    indices = [skeleton.bone_index[name.replace("_joint", "_skel")] for name in rig.names]
    local = np.tile(np.eye(3), (len(qpos), skeleton.nbjoints, 1, 1))
    local[:, 0] = Rotation.from_quat(np.roll(qpos[:, 3:7], -1, axis=1)).as_matrix()
    # The MJCF contains fixed joint-frame rotations in addition to hinge angles.
    offsets = rig.model.body_quat[rig.model.jnt_bodyid[1:]]
    fixed = Rotation.from_quat(np.roll(offsets, -1, axis=1)).as_matrix()
    hinges = qpos[:, 7:, None] * rig.model.jnt_axis[1:]
    local[:, indices] = fixed @ Rotation.from_rotvec(hinges.reshape(-1, 3)).as_matrix().reshape(
        -1, 29, 3, 3
    )
    rotations = torch.as_tensor(BASIS @ local @ BASIS.T, device=model.device, dtype=torch.float32)
    positions = torch.as_tensor(qpos[:, :3] @ BASIS.T, device=model.device, dtype=torch.float32)
    return model.motion_rep(rotations[None], positions[None], to_normalize=True)


class Engine:
    def __init__(self):
        from generate import MODEL, MujocoQposConverter, load_model, load_text_encoder

        self.encoder = load_text_encoder(mode="local", device="cuda")
        self.model = load_model(
            MODEL, device="cuda", text_encoder=False, checkpoints_dir=str(ARDY.checkpoints)
        )
        self.converter = MujocoQposConverter(self.model.skeleton)

    def generate(self, req, goals):
        from generate import sample

        conditions = [goals.bind(self.model.skeleton)] if req["constraints"] else []
        history = encode_history(np.asarray(req["history"]), goals, self.model)
        feat, _ = self.encoder([req["text"]])
        qpos = sample(
            self.model,
            self.converter,
            feat[0].float(),
            req["frames"],
            req["seed"],
            history=history,
            conditions=conditions,
        )
        return {"qpos": qpos.tolist(), "joints": goals.names, "fps": int(self.model.motion_rep.fps)}


def main():
    channel, sys.stdout = sys.stdout, sys.stderr
    engine = None
    for line in sys.stdin:
        try:
            req = json.loads(line)
            try:
                goals = Constraints(req, ARDY.g1_mjcf)
            except ValueError as error:
                response = {"error": str(error)}
            except (KeyError, TypeError, AttributeError, IndexError, OverflowError):
                response = {
                    "error": "Invalid ARDY keyframe. Check link names, times and pose fields."
                }
            else:
                if engine is None:
                    engine = Engine()
                response = engine.generate(req, goals)
        except Exception:
            traceback.print_exc()
            response = {"error": "Local ARDY inference failed. See host log."}
        print(json.dumps(response, allow_nan=False), file=channel, flush=True)


if __name__ == "__main__":
    main()
