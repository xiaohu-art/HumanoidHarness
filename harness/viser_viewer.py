"""Inspect synchronized ego, wrist and FK views in Viser, live or by turn."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import json
from pathlib import Path
from threading import Event
from time import sleep

import glfw
from mujoco import gl_context, glfw as mj_glfw
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import viser

from .kinematics.viewer import FKViewer, IMAGE_SIZE, SIDES

USE_GLFW = gl_context.GLContext is mj_glfw.GLContext


def quaternions(matrices):
    return Rotation.from_matrix(matrices).as_quat(scalar_first=True)


class ViserViewer:
    """Share the same joint reconstruction between a 3D scene and the FK panels."""

    def __init__(self, task, port=8080):
        self.fk = FKViewer()
        self.observation = None
        self.server = server = viser.ViserServer(
            host="127.0.0.1", port=port, label=f"G1  /  {task}", verbose=False
        )
        server.gui.configure_theme(
            control_width="large",
            dark_mode=True,
            show_logo=False,
            show_share_button=False,
            brand_color=(53, 213, 197),
        )
        server.gui.main_panel.dock_left()
        server.gui.main_panel.set_width(450)
        self.status = server.gui.add_markdown("Waiting for the first frame…", order=1)
        views = server.gui.add_button_group(
            "Camera", ("Body", "Top", "Side", "Left", "Right"), order=2
        )
        views.on_click(self.change_view)
        self.ego = server.gui.add_image(
            np.zeros((360, 640, 3), np.uint8),
            label="First-person RGB",
            order=3,
            format="png",
        )
        self.wrists = server.gui.add_image(
            np.zeros((480, 1280, 3), np.uint8),
            label="Left wrist   |   Right wrist",
            order=4,
            format="png",
            visible=False,
        )
        self.panels = server.gui.add_image(
            np.zeros((*IMAGE_SIZE[::-1], 3), np.uint8),
            label="Forward kinematics",
            order=5,
            format="png",
        )
        server.gui.add_markdown(
            "**Teal** · left hand　 **Orange** · right hand", order=6
        )
        server.initial_camera.position = (1.52, -1.14, 0.38)
        server.initial_camera.look_at = (0.1, 0, -0.18)
        server.initial_camera.up = (0, 0, 1)
        server.initial_camera.fov = np.deg2rad(47)
        server.scene.add_grid(
            "/Reference",
            plane="xy",
            width=2,
            height=2,
            cell_size=0.1,
            section_size=0.5,
            position=(0, 0, -1),
            cell_color=(61, 74, 88),
            section_color=(106, 123, 139),
            shadow_opacity=0,
        )
        self.axes = {
            side: server.scene.add_frame(
                f"/Palms/{side}", axes_length=0.07, axes_radius=0.002
            )
            for side in SIDES
        }
        self.meshes = []
        m = self.fk.model
        for i in self.fk.visuals:
            mesh = m.mesh(m.geom_dataid[i])
            v, f = int(mesh.vertadr[0]), int(mesh.faceadr[0])
            self.meshes.append(
                server.scene.add_mesh_simple(
                    f"/G1/{mesh.name}",
                    m.mesh_vert[v : v + mesh.vertnum[0]],
                    m.mesh_face[f : f + mesh.facenum[0]],
                    color=tuple((m.geom_rgba[i, :3] * 255).astype(int).tolist()),
                    cast_shadow=False,
                    receive_shadow=False,
                )
            )
        print(f"G1 viewer: http://127.0.0.1:{server.get_port()}", flush=True)

    def change_view(self, event):
        view = event.target.value
        camera = event.client.camera
        if view in ("Left", "Right"):
            side = view.lower()
            pos, rot = self.fk.hands[side]
            target = pos + rot[:, 0] * 0.06
            eye = target + rot @ [0.06, -0.29 if side == "left" else 0.29, 0.16]
            up = rot[:, 0]
        else:
            eye, target, up = {
                "Body": ((1.52, -1.14, 0.38), (0.1, 0, -0.18), (0, 0, 1)),
                "Top": ((0.22, 0, 1.55), (0.22, 0, 0), (1, 0, 0)),
                "Side": ((0.26, -1.6, 0.08), (0.26, 0, 0.08), (0, 0, 1)),
            }[view]
        with event.client.atomic():
            camera.position = eye
            camera.look_at = target
            camera.up_direction = up

    def show(self, state, frame):
        joints = state["joint_positions"]
        panels = frame.get("fk")
        if panels is None:
            panels = self.fk.render(joints)
        else:
            self.fk.update(joints)
        d, ids = self.fk.data, self.fk.visuals
        rotations = quaternions(d.geom_xmat[ids].reshape(-1, 3, 3))
        with self.server.atomic():
            for mesh, xyz, wxyz in zip(self.meshes, d.geom_xpos[ids], rotations):
                mesh.position = xyz
                mesh.wxyz = wxyz
            for side, axes in self.axes.items():
                axes.position, rot = self.fk.hands[side]
                axes.wxyz = quaternions(rot)
            self.ego.image = frame["rgb"]
            self.wrists.visible = "left_wrist" in frame
            if self.wrists.visible:
                self.wrists.image = np.hstack(
                    (frame["left_wrist"], frame["right_wrist"])
                )
            self.panels.image = panels
            self.status.content = (
                f"**{state['mode']}**　 {state['sim_time']:.2f} s　 ·　 Torso frame"
            )

    def stream(self, simulation, camera, source, stop):
        """Switch between live camera captures and the last policy observation."""
        last = None
        try:
            while not stop.wait(0.1):
                if not self.server.get_clients():
                    continue
                if source.value == "Agent":
                    observation = self.observation
                    if observation is not None and observation is not last:
                        self.show(*observation)
                        last = observation
                else:
                    self.show(*simulation.capture(camera, depth=False))
                    last = None
        finally:
            if USE_GLFW:
                glfw.make_context_current(None)

    def close(self):
        self.server.stop()
        self.fk.close()


@contextmanager
def live_view(simulation):
    from adapter.rendering import RobotCameras

    adapter = simulation.adapter
    with (
        closing(ViserViewer(adapter.task_id)) as viewer,
        closing(RobotCameras(adapter.env)) as camera,
        ThreadPoolExecutor(1) as pool,
    ):
        # GLFW windows must be created and destroyed on the main thread.
        if USE_GLFW:
            viewer.show(*simulation.capture(camera, depth=False))
            glfw.make_context_current(None)
        source = viewer.server.gui.add_dropdown("Source", ("Live", "Agent"), order=0)
        stop = Event()
        job = pool.submit(viewer.stream, simulation, camera, source, stop)
        try:
            yield viewer
        finally:
            stop.set()
            job.result()


def replay(episode, port):
    """Read saved observations without launching the agent or task environment."""
    transcript = json.loads((episode / "transcript.json").read_text())
    turns = [msg["content"] for msg in transcript if msg["role"] == "user"]
    with closing(ViserViewer(episode.parent.name, port)) as viewer:
        slider = viewer.server.gui.add_slider("Turn", 1, len(turns), 1, 1, order=0)
        last = None
        while True:
            turn = slider.value
            if turn != last:
                text, *pictures = turns[turn - 1]
                state = json.loads(text["text"])["state"]
                frame = {}
                for picture in pictures:
                    path = episode / picture["file"]
                    view = path.stem.partition("_")[2] or "rgb"
                    with Image.open(path) as image:
                        frame[view] = np.asarray(image.convert("RGB"))
                viewer.show(state, frame)
                last = turn
            sleep(0.05)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    try:
        replay(args.episode, args.port)
    except KeyboardInterrupt:
        pass
