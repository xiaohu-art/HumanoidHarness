"""A detection in one calibrated RGB image, shared with the Python worker."""

from dataclasses import dataclass

import numpy as np


@dataclass(eq=False)
class Mask:
    id: int
    cam: str
    label: str
    score: float
    pixels: np.ndarray
    sim_time: float
    intrinsics: np.ndarray
    camera_to_torso: np.ndarray

    @property
    def area(self):
        return np.count_nonzero(self.pixels)

    @property
    def box(self):
        """Inclusive (left, top, right, bottom) pixel bounds."""
        v, u = np.nonzero(self.pixels)
        return int(u.min()), int(v.min()), int(u.max()), int(v.max())

    @property
    def centroid(self):
        v, u = np.nonzero(self.pixels)
        return float(u.mean()), float(v.mean())

    def __repr__(self):
        u, v = self.centroid
        return (
            f"Mask#{self.id}({self.cam}, {self.label!r}, score={self.score:.3f}, "
            f"box={self.box}, centroid=({u:.1f}, {v:.1f}), "
            f"area={self.area}, t={self.sim_time:.3f})"
        )
