"""Build the G1 kinematic description from static robot assets."""

from math import radians
import xml.etree.ElementTree as ET

from config import DOJO


def kinematic_urdf() -> str:
    """Keep the URDF link tree and align it with the simulated G1."""
    source = ET.parse(DOJO.g1_urdf).getroot()
    model = ET.parse(DOJO.g1_mjcf)
    robot = ET.Element("robot", source.attrib)
    for link in source.findall("link"):
        ET.SubElement(robot, "link", link.attrib)

    for joint in source.findall("joint"):
        name = joint.get("name")
        # The simulator uses different waist and shoulder frame origins.
        if name in (
            "waist_roll_joint",
            "waist_pitch_joint",
            "left_shoulder_pitch_joint",
            "right_shoulder_pitch_joint",
        ):
            child = joint.find("child").get("link")
            body = model.find(f".//body[@name='g1_{child}']")
            joint.find("origin").set("xyz", body.get("pos", "0 0 0"))
        if name.endswith("hand_thumb_1_joint"):
            thumb = model.find(f".//joint[@name='g1_{name}']")
            lower, upper = map(float, thumb.get("range").split())
            joint.find("limit").attrib.update(
                lower=f"{radians(lower):.8f}", upper=f"{radians(upper):.8f}"
            )
        robot.append(joint)

    ET.indent(robot)
    return ET.tostring(robot, encoding="unicode")
