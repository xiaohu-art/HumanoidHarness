"""Convert episode-local G1 keyframes to ARDY's sparse conditioning channels."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

# MuJoCo forward/left/up -> ARDY left/up/forward.
BASIS = np.eye(3)[[1, 2, 0]]
ALIASES = {
    "left_hand": "left_wrist_yaw_link",
    "right_hand": "right_wrist_yaw_link",
    "left_foot": "left_ankle_roll_link",
    "right_foot": "right_ankle_roll_link",
}


def vector(value, size):
    arr = np.asarray(value)
    if arr.shape != (size,) or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError(f"Expected {size} finite numbers")
    return arr.astype(float)


def rotation(rpy):
    return Rotation.from_euler("xyz", vector(rpy, 3)).as_matrix()


def insert(mapping, key, value):
    if key in mapping and not np.allclose(value, mapping[key], atol=1e-5, rtol=0):
        raise ValueError(f"Conflicting motion constraints at {key}")
    mapping[key] = value


@lru_cache(maxsize=1)
def rig(xml):
    import mujoco

    return mujoco.MjModel.from_xml_path(str(xml))


class Constraints:
    """One constraint set with at most one value per frame, joint and channel."""

    def __init__(self, request, xml):
        self.xy, self.headings, self.heights = {}, {}, {}
        self.positions, self.rotations = {}, {}
        self.frames = request["frames"]
        self.seconds = request["seconds"]
        spec = request.get("constraints") or {}
        if not isinstance(spec, dict) or set(spec) - {"root", "links", "full_body", *ALIASES}:
            raise ValueError("Expected root, links, full_body or a hand/foot name")
        self.model = rig(xml)
        self.names = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        self.links = {
            self.model.body(int(self.model.jnt_bodyid[i])).name: name.replace("_joint", "_skel")
            for i, name in enumerate(self.names, 1)
        }
        self.links["pelvis"] = "pelvis_skel"
        for key in spec.get("root", []):
            if len(key) not in (3, 4):
                raise ValueError("root expects [t, x, y] or [t, x, y, yaw]")
            frame = self.frame(key[0])
            insert(self.xy, frame, vector(key[1:3], 2))
            if len(key) == 4:
                self.heading(frame, vector(key[3:], 1)[0])

        # Explicit pelvis poses also serve as waypoints for sparse link positions.
        poses = spec.get("full_body", [])
        for pose in poses:
            if not isinstance(pose, dict) or set(pose) - {"t", "position", "rotation", "joints", "qpos"}:
                raise ValueError("full_body expects a time and a joint pose or qpos")
            frame = self.frame(pose["t"])
            if "qpos" in pose:
                if len(pose) != 2:
                    raise ValueError("qpos already includes all joints and the pelvis pose")
                q = vector(pose["qpos"], 36)
                self.pelvis(frame, q[:3], Rotation.from_quat(q[[4, 5, 6, 3]]).as_matrix())
            elif "joints" in pose:
                self.pelvis(
                    frame,
                    vector(pose["position"], 3) if "position" in pose else None,
                    rotation(pose["rotation"]) if "rotation" in pose else None,
                )
            else:
                raise ValueError("Supply joints or qpos for a full-body pose")

        links = spec.get("links", {})
        if not isinstance(links, dict):
            raise ValueError("links must map G1 link names to keyframes")
        for name, rows in [*links.items(), *((n, spec[n]) for n in ALIASES if n in spec)]:
            link = name.removeprefix("g1_")
            link = ALIASES.get(link, link)
            if link not in self.links:
                raise ValueError(f"Unsupported ARDY G1 link: {link}")
            for row in rows:
                if isinstance(row, dict):
                    if set(row) - {"t", "position", "rotation"} or not (
                        {"position", "rotation"} & set(row)
                    ):
                        raise ValueError("Link keyframes need t and position and/or rotation")
                    frame = self.frame(row["t"])
                    pos = vector(row["position"], 3) if "position" in row else None
                    rot = rotation(row["rotation"]) if "rotation" in row else None
                else:
                    if len(row) not in (4, 7):
                        raise ValueError("Expected [t,x,y,z] optionally followed by roll,pitch,yaw")
                    frame = self.frame(row[0])
                    pos = vector(row[1:4], 3)
                    rot = rotation(row[4:]) if len(row) == 7 else None
                if link == "pelvis":
                    self.pelvis(frame, pos, rot)
                else:
                    self.joint(frame, self.links[link], pos, rot)

        self.interpolate_roots({t for t, _ in self.positions} | {self.frame(p["t"]) for p in poses})
        for pose in poses:
            self.full_body(pose, request["current"])

    def frame(self, t):
        if type(t) not in (int, float) or not 0 <= t <= self.seconds:
            raise ValueError("Keyframe time must be in seconds within this motion")
        return min(round(t * 25), self.frames - 1)

    def heading(self, frame, yaw):
        insert(self.headings, frame, np.array([np.cos(yaw), np.sin(yaw)]))

    def pelvis(self, frame, pos, rot):
        if pos is not None:
            insert(self.xy, frame, pos[:2])
            insert(self.heights, frame, pos[2])
        if rot is not None:
            self.heading(frame, np.arctan2(rot[1, 0], rot[0, 0]))
            self.joint(frame, "pelvis_skel", None, rot)

    def interpolate_roots(self, frames):
        # ARDY requires a ground projection on every frame with global positions.
        points = {0: np.zeros(2), **self.xy}
        times = sorted(points)
        path = np.array([points[t] for t in times])
        for t in frames - self.xy.keys():
            self.xy[t] = np.array([np.interp(t, times, column) for column in path.T])

    def joint(self, frame, bone, pos, rot):
        if pos is not None:
            insert(self.positions, (frame, bone), BASIS @ pos)
        if rot is not None:
            insert(self.rotations, (frame, bone), BASIS @ rot @ BASIS.T)

    def full_body(self, pose, current):
        """G1 forward kinematics in a standalone robot model, never the live scene."""
        import mujoco

        t = self.frame(pose["t"])
        data = mujoco.MjData(self.model)
        if "qpos" in pose:
            data.qpos[:] = vector(pose["qpos"], 36)
            data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
        else:
            joints = pose["joints"]
            if isinstance(joints, dict):
                values = {n: current["g1_" + n] for n in self.names}
                for name, value in joints.items():
                    joint = name.removeprefix("g1_")
                    if joint not in values:
                        raise ValueError(f"Expected a G1 body joint: {name}")
                    values[joint] = value
                joints = list(values.values())
            data.qpos[7:] = vector(joints, 29)
            data.qpos[:2] = self.xy[t]
            data.qpos[2] = self.heights.get(t, 0.76)
            h = self.headings.get(t, [1, 0])
            default = rotation([0, 0, np.arctan2(h[1], h[0])])
            rot = self.rotations.get((t, "pelvis_skel"), BASIS @ default @ BASIS.T)
            data.qpos[3:7] = np.roll(Rotation.from_matrix(BASIS.T @ rot @ BASIS).as_quat(), 1)
        mujoco.mj_kinematics(self.model, data)
        for name, bone in self.links.items():
            body = data.body(name)
            rot = body.xmat.reshape(3, 3)
            if name == "pelvis":
                self.pelvis(t, body.xpos, rot)
            else:
                self.joint(t, bone, body.xpos, rot)

    def bind(self, skeleton):
        """Add the four virtual G1 hand/toe endpoints for explicit end poses."""
        self.indices = skeleton.bone_index
        neutral = skeleton.neutral_joints.detach().cpu().numpy()
        for alias in ALIASES:
            base, tip = getattr(skeleton, alias + "_joint_names")
            offset = neutral[self.indices[tip]] - neutral[self.indices[base]]
            for (frame, bone), rot in self.rotations.items():
                if bone == base and (frame, base) in self.positions:
                    insert(self.positions, (frame, tip), self.positions[frame, base] + rot @ offset)
        return self

    def update_constraints(self, data_dict, index_dict):
        """Native ARDY condition-set protocol. Keep position and rotation masks independent."""
        import torch

        for name, values in (
            ("root_2d", {t: p[::-1] for t, p in self.xy.items()}),
            ("global_root_heading", self.headings),
            ("root_y_pos", self.heights),
            ("global_joints_positions", {(t, self.indices[n]): p for (t, n), p in self.positions.items()}),
            ("global_joints_rots", {(t, self.indices[n]): r for (t, n), r in self.rotations.items()}),
        ):
            if values:
                keys = sorted(values)
                index_dict[name].append(torch.tensor(keys, dtype=torch.long))
                data_dict[name].append(
                    torch.tensor(np.asarray([values[k] for k in keys]), dtype=torch.float32)
                )
