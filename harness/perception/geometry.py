"""Calibrated G1 camera poses and ego RGB-D projection."""

import numpy as np


class Geometry:
    """Convert between image pixels, optical camera coordinates and g1_torso_link."""

    def __init__(self, camera):
        self.focal = camera.height / (2 * np.tan(np.radians(camera.fovy) / 2))
        # Integer pixel coordinates refer to pixel centres.
        self.cx = (camera.width - 1) / 2
        self.cy = (camera.height - 1) / 2
        self.far = camera.far

        self.camera = camera
        self.ego_pose = self.mount(camera.rig, camera.up)
        self.eye = self.ego_pose[:3, 3]
        self.rotation = self.ego_pose[:3, :3]

    @staticmethod
    def mount(rig, up):
        """Map optical coordinates (right, down, forward) to the mounting link."""
        _, eye, forward = rig
        forward = np.array(forward, dtype=float)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((right, down, forward))
        pose[:3, 3] = eye
        return pose

    def camera_pose(self, cam, kinematics, joints):
        """Map a camera to the torso using measured joints at image capture."""
        if cam == "ego":
            return self.ego_pose.copy()
        side = cam.removesuffix("_wrist")
        mount = self.mount(self.camera.wrists[cam], self.camera.wrist_up[cam])
        mount[:3, 3] -= kinematics.arms[side].palm_offset
        return kinematics.fk(joints, side) @ mount

    def valid_depth(self, depth):
        """Select pixels with a visible surface, in the same order as the cloud."""
        # MuJoCo's background depth rounds slightly below the far plane.
        return (depth > 0) & (depth < 0.99 * self.far)

    def pixel_to_camera(self, u, v, depth):
        """Unproject a depth image or optical-axis distance in metres to XYZ."""
        z = np.asarray(depth)
        if z.ndim == 2:
            z = z[v, u]
        z = np.where(self.valid_depth(z), z, np.nan)
        u, v, z = np.broadcast_arrays(u, v, z)
        x = (u - self.cx) * z / self.focal
        y = (v - self.cy) * z / self.focal
        return np.stack((x, y, z), axis=-1)

    def camera_to_torso(self, xyz):
        """Transform camera points (right, down, forward) into torso coordinates."""
        return np.asarray(xyz) @ self.rotation.T + self.eye

    def pixel_to_torso(self, u, v, depth):
        """Return the visible surface at pixel (u, v) in torso coordinates."""
        return self.camera_to_torso(self.pixel_to_camera(u, v, depth))

    def torso_to_pixel(self, xyz):
        """Project torso points to floating-point (u, v). Points behind return NaN."""
        camera = (np.asarray(xyz) - self.eye) @ self.rotation
        z = camera[..., 2:3]
        scale = self.focal / np.where(z > 0, z, np.nan)
        return camera[..., :2] * scale + [self.cx, self.cy]

    def depth_to_pointcloud(self, depth, mask=None):
        """Return valid torso points in image row order, optionally inside a mask."""
        valid = self.valid_depth(depth)
        if mask is not None:
            valid &= np.asarray(mask, dtype=bool)
        v, u = np.nonzero(valid)
        return self.pixel_to_torso(u, v, depth)
