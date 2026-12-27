"""Torso-relative G1 mesh and fixed views reconstructed from joint angles."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import DOJO
from .fk import palm_offset


SIDES = ("left", "right")
COLORS = ((53, 213, 197), (255, 164, 80))
WIDTH, HEIGHT = 480, 352
IMAGE_SIZE = (2 * WIDTH + 3, 2 * HEIGHT + 3)


def robot_model():
    """Load only the static G1 asset, resolving its original absolute STL paths."""
    xml = ET.parse(DOJO.g1_mjcf)
    for mesh in xml.iter("mesh"):
        path = DOJO.g1_meshes / Path(mesh.get("file")).name
        mesh.set("file", str(path))
    return mujoco.MjModel.from_xml_string(
        ET.tostring(xml.getroot(), encoding="unicode")
    )


class FKViewer:
    """A private model with no scene, task objects or measured world pose."""

    def __init__(self):
        self.model = m = robot_model()
        self.data = mujoco.MjData(m)
        self.names = [m.joint(i).name for i in m.actuator_trnid[:, 0]]
        self.indices = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.visuals = np.flatnonzero(m.geom_group == 1)
        self.hands = {}
        m.vis.headlight.ambient[:] = 0.37
        m.vis.headlight.diffuse[:] = 0.83
        m.vis.headlight.specular[:] = 0.22
        for i in self.visuals:
            name = m.mesh(m.geom_dataid[i]).name
            for side, color, group in zip(SIDES, COLORS, (3, 4)):
                if name.startswith(f"g1_{side}_hand_"):
                    m.geom_group[i] = group
                    m.geom_rgba[i, :3] = np.array(color) / 255
                elif name.startswith(f"g1_{side}_wrist_"):
                    m.geom_rgba[i, :3] = 0.7 * np.array(color) / 255
                elif name.startswith(f"g1_{side}_") and any(
                    part in name for part in ("hip", "knee", "ankle")
                ):
                    m.geom_group[i] = 5
        self.options = mujoco.MjvOption()
        self.options.sitegroup[:] = 0
        self.renderer = None
        self.font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
        self.small = ImageFont.truetype("DejaVuSans.ttf", 15)

    def update(self, joints):
        """Invert the FK torso transform so every mesh is in the torso frame."""
        m, d = self.model, self.data
        d.qpos[self.indices] = [joints[name] for name in self.names]
        d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        mujoco.mj_kinematics(m, d)
        torso = d.body("g1_torso_link")
        d.qpos[:3] = -torso.xmat.reshape(3, 3).T @ torso.xpos
        mujoco.mju_negQuat(d.qpos[3:7], torso.xquat)
        mujoco.mj_fwdPosition(m, d)
        for side in SIDES:
            wrist = d.body(f"g1_{side}_wrist_yaw_link")
            rotation = wrist.xmat.reshape(3, 3)
            self.hands[side] = (wrist.xpos + rotation @ palm_offset(side), rotation)

    def panel(self, center, eye, up, span, groups, title, caption, color):
        """Render an orthographic panel with a metric grid behind the robot."""
        self.options.geomgroup[:] = 0
        self.options.geomgroup[list(groups)] = 1
        self.renderer.update_scene(self.data, scene_option=self.options)
        forward = -np.asarray(eye) / np.linalg.norm(eye)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        self.renderer.scene.lights[0].dir[:] = forward - 0.4 * up + 0.28 * right
        for cam in self.renderer.scene.camera:
            cam.orthographic = 1
            cam.pos = center - 2 * forward
            cam.forward, cam.up = forward, up
            cam.frustum_near, cam.frustum_far = 0.01, 4
            cam.frustum_center = 0
            cam.frustum_top, cam.frustum_bottom = span / 2, -span / 2
        rgb = self.renderer.render()
        grid = Image.new("RGB", (WIDTH, HEIGHT), "#132338")
        draw = ImageDraw.Draw(grid)
        pitch = HEIGHT / span * (0.1 if len(groups) > 1 else 0.02)
        for k in range(-12, 13):
            x, y = WIDTH / 2 + k * pitch, HEIGHT / 2 + k * pitch
            draw.line((x, 0, x, HEIGHT), fill="#20354b")
            draw.line((0, y, WIDTH, y), fill="#20354b")
        grid.paste(Image.fromarray(rgb), mask=Image.fromarray(rgb.any(axis=2)))
        draw.rectangle((0, 0, WIDTH, 33), fill="#0b1728")
        draw.text((13, 6), title, font=self.font, fill=color)
        draw.text(
            (WIDTH - 12, 8), caption, font=self.small, fill="#d2deef", anchor="rt"
        )
        return grid

    def render(self, joints):
        self.update(joints)
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        panels = [
            self.panel(
                [0.22, 0, 0],
                [0, 0, 1],
                [1, 0, 0],
                1.18,
                (1, 3, 4),
                "TOP",
                "Forward up   /   10 cm grid",
                "white",
            ),
            self.panel(
                [0.22, 0, 0.08],
                [0.45, -1, 0.22],
                [0, 0, 1],
                1.32,
                (1, 3, 4),
                "RIGHT OBLIQUE",
                "10 cm grid",
                "white",
            ),
        ]
        for side, sign, color, group in zip(SIDES, (1, -1), COLORS, (3, 4)):
            pos, rot = self.hands[side]
            xyz = "  ".join(f"{v:+.3f}" for v in pos)
            panels.append(
                self.panel(
                    pos + rot @ [0.098, -sign * 0.03, 0],
                    rot @ [0.22, -sign, 0.72],
                    rot[:, 0],
                    0.27,
                    (group,),
                    f"{side.upper()} HAND",
                    f"XYZ   {xyz} m",
                    color,
                )
            )
        image = Image.new("RGB", IMAGE_SIZE, "#57718b")
        for i, panel in enumerate(panels):
            image.paste(panel, ((i % 2) * (WIDTH + 3), (i // 2) * (HEIGHT + 3)))
        return np.asarray(image)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
