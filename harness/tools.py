"""Python tools for a single HumanoidDojo episode."""

from itertools import count

import numpy as np

from .kinematics import Kinematics
from .perception import Geometry, Mask, segment, visual_hull
from .planner import ArdyPlanner
from .planner.move import plan_move


CAMERAS = {"ego": "rgb", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}


class RobotTools:
    """Read sensors and issue actions in 20 ms control steps."""

    hull = staticmethod(visual_hull)

    def __init__(self, adapter, *, simulation=None):
        self.simulation = simulation
        self.control = simulation or adapter
        self.kinematics = Kinematics(adapter.env.model)
        self.geometry = Geometry(adapter.camera)
        self.observation = None
        self.mask_ids = count(1)
        self.ego_masks = {}
        self.ardy = ArdyPlanner()
        self.controller = adapter.controller

    def close(self):
        self.ardy.close()

    def move(
        self,
        text=None,
        *,
        duration=1.0,
        velocity=None,
        constraints=None,
        joints=None,
        fingers=None,
        seed=0,
    ) -> dict:
        """Execute all requested channels on one timeline and return the measured state."""
        if self.control.done:
            return self.state()
        move = plan_move(self, text, duration, velocity, constraints, joints, fingers, seed)
        self.observation = None
        return self.control.execute_move(move)

    def state(self) -> dict:
        """Read joint and IMU measurements without stepping."""
        return self.control.observe()

    def snapshot(self, rgbd=True):
        """Pin the images and measured joints used by subsequent segmentation calls."""
        if self.simulation:
            state, frame = self.simulation.snapshot(rgbd)
        else:
            state, frame = self.state(), self.control.render() if rgbd else None
        self.observation = (state, frame) if rgbd else None
        return state, frame

    def look(self) -> dict:
        """Refresh synchronized ego RGB-D and the two wrist RGB images."""
        return self.snapshot()[1]

    def find(self, cam: str, text: str, *, threshold: float = 0.5) -> list[Mask]:
        """Segment the current observation with SAM 3, highest score first."""
        state, frame = self.observation or self.snapshot()
        rgb = frame[CAMERAS[cam]]
        intrinsics = self.geometry.camera.intrinsics(cam)
        pose = self.geometry.camera_pose(cam, self.kinematics, state["joint_positions"])
        masks = []
        for score, pixels in segment(rgb, text, threshold):
            mask = Mask(
                next(self.mask_ids),
                cam,
                text,
                score,
                pixels,
                state["sim_time"],
                intrinsics,
                pose,
            )
            if cam == "ego":
                # Detections in the same image share a single depth buffer.
                self.ego_masks[mask.id] = (np.packbits(pixels), frame["depth"])
            masks.append(mask)
        return masks

    def pixel_to_torso(self, u, v) -> np.ndarray:
        """Unproject current image pixels to visible surfaces in the torso frame."""
        return self.geometry.pixel_to_torso(u, v, self.control.render()["depth"])

    def torso_to_pixel(self, xyz) -> np.ndarray:
        """Project torso coordinates in metres onto the ego image."""
        return self.geometry.torso_to_pixel(xyz)

    def pointcloud(self, mask=None) -> np.ndarray:
        """Use capture-time depth for an ego Mask and live depth for raw pixels."""
        if isinstance(mask, Mask):
            mask = mask.id
        if isinstance(mask, int):
            if mask not in self.ego_masks:
                raise ValueError("Only ego masks have aligned depth")
            packed, depth = self.ego_masks[mask]
            pixels = np.unpackbits(packed, count=depth.size).reshape(depth.shape)
            return self.geometry.depth_to_pointcloud(depth, pixels)
        return self.geometry.depth_to_pointcloud(self.control.render()["depth"], mask)

    def palm_pose(self, side: str) -> np.ndarray:
        """Return the measured left or right palm pose in the torso frame."""
        return self.kinematics.fk(self.state()["joint_positions"], side)

    def solve_palm(
        self, side: str, target, *, max_joint_change: float = 0.5
    ) -> dict[str, float] | None:
        """Solve a torso-frame xyz or 4x4 pose without moving the arm."""
        joints = self.state()["joint_positions"]
        return self.kinematics.ik(joints, target, side, max_joint_change=max_joint_change)

    def solve_palms(
        self, left_target, right_target, *, max_joint_change: float = 0.5
    ) -> dict[str, float] | None:
        """Solve both arms from one joint snapshot without commanding motion."""
        joints = self.state()["joint_positions"]
        targets = {}
        for side, target in (("left", left_target), ("right", right_target)):
            solution = self.kinematics.ik(joints, target, side, max_joint_change=max_joint_change)
            if solution is None:
                return None
            targets.update(solution)
        return targets
