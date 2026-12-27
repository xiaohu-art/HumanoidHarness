"""Host-side boundary for calls from the untrusted Python process."""

import base64
from inspect import signature
import math

import numpy as np
from requests import RequestException

from .perception import Mask
from .planner import MotionError
from .tools import CAMERAS


PUBLIC_METHODS = (
    "state",
    "look",
    "find",
    "pixel_to_torso",
    "torso_to_pixel",
    "pointcloud",
    "palm_pose",
    "solve_palm",
    "solve_palms",
    "move",
)


def encode_array(value):
    """Only the trusted host sends binary arrays. Requests contain plain JSON."""
    if isinstance(value, Mask):
        fields = vars(value).copy()
        fields["pixels"] = np.packbits(value.pixels)
        return {"sam3_mask": fields, "shape": value.pixels.shape}
    if not isinstance(value, np.ndarray) or value.dtype.hasobject:
        raise TypeError("Unsupported robot result")
    return {
        "array": base64.b64encode(value.tobytes()).decode("ascii"),
        "dtype": value.dtype.str,
        "shape": value.shape,
    }


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


class RobotRPC:
    def __init__(self, robot):
        self.methods = {name: getattr(robot, name) for name in PUBLIC_METHODS}

    def validate(self, name, values):
        # plan_move also validates standalone calls before installing any command.
        if name == "move":
            return
        for key, value in values.items():
            if key == "side":
                if value not in ("left", "right"):
                    raise ValueError("Use left or right")
            elif key == "cam":
                if value not in CAMERAS:
                    raise ValueError("Use ego, left_wrist or right_wrist")
            elif key == "text":
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Expected a nonempty text prompt")
            elif key == "threshold":
                if not number(value) or not 0 <= value <= 1:
                    raise ValueError("Expected a confidence threshold between 0 and 1")
            elif key == "mask":
                if isinstance(value, dict) and type(value.get("mask_id")) is int:
                    values[key] = value["mask_id"]
                elif value is not None:
                    mask = np.asarray(value)
                    if mask.dtype.kind != "b" or mask.ndim != 2:
                        raise ValueError("Expected a boolean image mask")
                    values[key] = mask
            elif key in ("target", "left_target", "right_target", "xyz", "u", "v"):
                a = np.asarray(value)
                if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
                    raise ValueError("Expected finite coordinates")
                if key.endswith("target") and a.shape not in ((3,), (4, 4)):
                    raise ValueError("Expected an XYZ point or a 4x4 pose")
                if key == "xyz" and a.shape[-1:] != (3,):
                    raise ValueError("Expected XYZ coordinates")
            elif not number(value):
                raise ValueError("Expected a finite number")
        if "u" in values:
            shape = np.broadcast_shapes(np.shape(values["u"]), np.shape(values["v"]))
            if math.prod(shape) > 640 * 360:
                raise ValueError("Pixel batch exceeds one image")

    def dispatch(self, request):
        # Never resolve names supplied by the worker on a live Python object.
        name = request["call"]
        if name not in self.methods:
            raise PermissionError("Unauthorized robot method")
        method = self.methods[name]
        try:
            bound = signature(method).bind(*request["args"], **request["kwargs"])
            self.validate(name, bound.arguments)
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            return {"error": f"Invalid {name} arguments: {exc}"}
        try:
            return {"result": method(*bound.args, **bound.kwargs)}
        except MotionError as exc:
            return {"error": str(exc)}
        except RequestException:
            return {"error": "SAM 3 request failed. Check the local segmentation service."}
        except (IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
            # Native exceptions can include a complete scene inventory.
            return {"error": f"{name} rejected the input ({type(exc).__name__})"}
