"""A single 50 Hz time axis for SONIC, generated motion, palms and Dex3."""

from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Protocol

import numpy as np

HZ = 50
OFFSETS = np.arange(0, 50, 5)
PAIRS = OFFSETS[:, None] + np.arange(2)


class BodyClip(Protocol):
    q: np.ndarray
    quat: np.ndarray


@dataclass
class Move:
    steps: int
    velocity: np.ndarray | None = None
    clip: BodyClip | None = None
    targets: dict[int, float] = field(default_factory=dict)
    holds: dict[int, Callable[[np.ndarray], np.ndarray]] = field(default_factory=dict)


def smooth(x):
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3 - 2 * u)


class Trajectory:
    """Sample only requested channels. All other body joints follow the source."""

    def __init__(self, move, current, rate, previous):
        self.move = move
        self.tick = 0
        self.start = current.copy()
        self.rate = rate.copy()
        self.goal = current.copy()
        self.active = np.zeros(29, bool)
        for index, value in move.targets.items():
            self.goal[index] = value
            if index < 29:
                self.active[index] = True
        self.controlled = self.active.copy()
        for index in move.holds:
            self.controlled[index : index + 7] = True
        self.release = previous & ~self.controlled

    def sample(self, q):
        """Modify paired samples before computing rates, including the look-ahead."""
        move = self.move
        t = self.tick + PAIRS + 1
        progress = smooth(t / move.steps)
        if self.active.any():
            mask = self.active
            # A text-generated reach retains its path up to the requested endpoint.
            if move.clip is not None:
                origin = q[..., mask]
            else:
                # Start with the incoming joint velocity and ease to the target.
                elapsed = np.minimum(t, min(10, move.steps))
                tangent = elapsed / HZ * (1 - elapsed / min(10, move.steps)) ** 2
                origin = self.start[:29][mask] + tangent[..., None] * self.rate[mask]
            q[..., mask] = origin + progress[..., None] * (self.goal[:29][mask] - origin)
        for index, project in move.holds.items():
            arm = slice(index, index + 7)
            q[..., arm] = project(q[..., arm])
        if move.velocity is not None and self.release.any():
            # A newly free arm joins the current stride without a position jump.
            start = self.start[:29][self.release]
            q[..., self.release] = start + smooth(t / 16)[..., None] * (
                q[..., self.release] - start
            )
        fingers = self.start[29:] + progress[0, 0] * (self.goal[29:] - self.start[29:])
        self.tick += 1
        return q[:, 0], (q[:, 1] - q[:, 0]) * HZ, fingers
