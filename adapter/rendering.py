"""Synchronized ego RGB-D, wrist RGB and an optional passive MuJoCo viewer."""

import time

import mujoco
import numpy as np


def set_visible_geometry(options):
    options.geomgroup[:] = [1, 1, 0, 1, 1, 0]
    options.sitegroup[:] = 0


class RobotCameras:
    """Use the ego calibration for geometry and the Full40 rigs for both wrists."""

    width, height = 640, 360

    def __init__(self, env):
        from g1_humanoidbench_cameras import camera_fovy, camera_rigs, camera_up

        self.env = env
        self.wrists = camera_rigs(scene=env.scene, task=env.task)
        self.rig = self.wrists.pop("ego_view")
        self.up = camera_up("ego_view")
        self.wrist_up = {name: camera_up(name) for name in self.wrists}
        self.fovy = camera_fovy("ego_view", scene=env.scene, task=env.task)
        self.far = env.model.vis.map.zfar * env.model.stat.extent
        self.options = mujoco.MjvOption()
        set_visible_geometry(self.options)
        self.renderer = None
        self.wrist_renderer = None

    def intrinsics(self, cam):
        """Read the active projection after rendering, including Full40's wrist frustum."""
        renderer = self.renderer if cam == "ego" else self.wrist_renderer
        view = renderer.scene.camera[0]
        w, h = renderer.width, renderer.height
        span = view.frustum_top - view.frustum_bottom
        half_width = view.frustum_width or 0.5 * span * w / h
        fx = w * view.frustum_near / (2 * half_width)
        fy = h * view.frustum_near / span
        return np.array([[fx, 0, (w - 1) / 2], [0, fy, (h - 1) / 2], [0, 0, 1]])

    def render(self, data, *, depth=True) -> dict:
        """Render all cameras from one live or copied physics snapshot."""
        from g1_humanoidbench_cameras import (
            RESOLUTION,
            camera_fovy,
            set_mujoco_camera,
            world_camera,
        )

        if self.renderer is None:
            self.renderer = mujoco.Renderer(
                self.env.model, height=self.height, width=self.width
            )
            width, height = RESOLUTION
            self.wrist_renderer = mujoco.Renderer(
                self.env.model, height=height, width=width
            )
        renderer = self.renderer
        renderer.update_scene(data, scene_option=self.options)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False
        eye, forward, up = world_camera(self.env.model, data, self.rig)
        # Keep MuJoCo's near/far planes in sync with Renderer.render() depth conversion.
        for camera in renderer.scene.camera:
            camera.pos[:] = eye
            camera.forward[:] = forward
            camera.up[:] = up
            camera.frustum_center = 0
            camera.frustum_top = camera.frustum_near * np.tan(np.radians(self.fovy) / 2)
            camera.frustum_bottom = -camera.frustum_top
        frame = {"rgb": renderer.render()}
        if depth:
            renderer.enable_depth_rendering()
            frame["depth"] = renderer.render()
            renderer.disable_depth_rendering()

        renderer = self.wrist_renderer
        renderer.update_scene(data, scene_option=self.options)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False
        for name, rig in self.wrists.items():
            pose = world_camera(self.env.model, data, rig)
            set_mujoco_camera(renderer.scene, *pose, fovy=camera_fovy(name))
            frame[name] = renderer.render()
        return frame

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        if self.wrist_renderer is not None:
            self.wrist_renderer.close()


class WholeBodyCamera:
    """External review camera. Keep a stable horizon and follow the robot across the floor."""

    shape = (720, 1280, 3)

    def __init__(self, env, pelvis):
        self.pelvis = pelvis
        self.options = mujoco.MjvOption()
        set_visible_geometry(self.options)
        self.camera = mujoco.MjvCamera()
        # Start slightly in front of the side view so a table ahead doesn't hide the feet.
        forward = env.data.xmat[pelvis].reshape(3, 3)[:, 0]
        self.camera.azimuth = np.degrees(np.arctan2(forward[1], forward[0])) + 108
        self.camera.elevation = -14
        self.camera.distance = 2.45
        self.camera.lookat[:2] = env.data.xpos[pelvis, :2]
        self.camera.lookat[2] = 0.78
        height, width, _ = self.shape
        self.renderer = mujoco.Renderer(env.model, height=height, width=width)

    def render(self, data):
        xy = data.xpos[self.pelvis, :2]
        self.camera.lookat[:2] += 0.12 * (xy - self.camera.lookat[:2])
        self.renderer.update_scene(data, camera=self.camera, scene_option=self.options)
        # Clip nearby walls in this view only, keeping the original field of view.
        for eye in self.renderer.scene.camera:
            near = self.camera.distance - 1.15
            scale = near / eye.frustum_near
            eye.frustum_near = near
            eye.frustum_top *= scale
            eye.frustum_bottom *= scale
            eye.frustum_center *= scale
            eye.frustum_width *= scale
        return self.renderer.render()

    def close(self):
        self.renderer.close()


class Viewer:
    """Show the simulation in real time while the adapter owns physics stepping."""

    def __init__(self, env):
        import mujoco.viewer

        self.paused = False
        self.handle = mujoco.viewer.launch_passive(
            env.model, env.data, key_callback=self.on_key, show_left_ui=False, show_right_ui=False
        )
        with self.handle.lock():
            set_visible_geometry(self.handle.opt)
            cam = self.handle.cam
            cam.lookat[:] = env.data.body("g1_pelvis").xpos
            cam.lookat[2] = 0.68
            cam.distance = 2.3
            cam.azimuth = 238
            cam.elevation = -12
        self.deadline = time.monotonic()

    def on_key(self, key):
        if key == 32:
            self.paused = not self.paused

    def sync(self, sim_time, mode):
        if not self.handle.is_running():
            return
        status = "Paused" if self.paused else mode
        self.handle.set_texts(
            (
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                f"G1    {status}    {sim_time:.2f} s",
                "",
            )
        )
        self.handle.sync()

    def wait(self, period):
        """Pace manual stepping when no background clock is running."""
        self.deadline = max(self.deadline + period, time.monotonic())
        time.sleep(max(0, self.deadline - time.monotonic()))

    def close(self):
        self.handle.close()
